"""Optional local CPU ONNX cross-encoder reranker (zero PyTorch, zero external API calls).

Uses token-length-bucketed dynamic batching so short atomic memories never pay padding overhead
for a single long passage in the same candidate pool. Defaults to
`Alibaba-NLP/gte-reranker-modernbert-base` (`onnx/model_int8.onnx`).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Protocol


class Reranker(Protocol):
    model_id: str

    @property
    def is_ready(self) -> bool: ...

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        """Return relevance logits (higher = more relevant), length == len(passages)."""
        ...


def bucket_indices_by_length(
    lengths: list[int],
    *,
    max_batch_size: int = 12,
    max_span: int = 24,
) -> list[list[int]]:
    """Group item indices into tight token-length buckets to minimize CPU padding waste."""
    if not lengths:
        return []
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    buckets: list[list[int]] = []
    cur: list[int] = []
    cur_min = 0
    for idx in order:
        ln = lengths[idx]
        if cur and (len(cur) >= max_batch_size or (ln - cur_min) > max_span):
            buckets.append(cur)
            cur = [idx]
            cur_min = ln
        else:
            if not cur:
                cur_min = ln
            cur.append(idx)
    if cur:
        buckets.append(cur)
    return buckets


class OnnxCrossEncoderReranker:
    """100% local CPU ONNX cross-encoder reranker via onnxruntime + tokenizers."""

    DEFAULT_REPO = "Alibaba-NLP/gte-reranker-modernbert-base"
    DEFAULT_ONNX_FILENAME = "onnx/model_int8.onnx"

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_REPO,
        onnx_filename: str = DEFAULT_ONNX_FILENAME,
        cache_dir: Path | None = None,
        max_length: int = 128,
        batch_size: int = 12,
        threads: int | None = None,
        defer_until_ready: bool = False,
    ) -> None:
        self.model_id = model_id
        self.onnx_filename = onnx_filename
        self.cache_dir = cache_dir
        self.max_length = max(32, int(max_length))
        self.batch_size = max(1, int(batch_size))
        self.threads = (
            max(1, int(threads))
            if threads is not None
            else min(12, max(2, (os.cpu_count() or 4) - 2))
        )
        self.defer_until_ready = defer_until_ready
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()
        self._pad_id: int = 0
        self._warmup_thread: threading.Thread | None = None
        self._ready: bool = False
        self._load_failed: bool = False

    @property
    def is_ready(self) -> bool:
        return self._ready and not self._load_failed

    def _ensure_loaded(self, *, force_retry: bool = False) -> None:
        if self._ready and not self._load_failed:
            return
        with self._lock:
            if self._ready and not self._load_failed:
                return
            if self._load_failed and not force_retry:
                return
            try:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
                from tokenizers import Tokenizer

                kw = {"cache_dir": str(self.cache_dir)} if self.cache_dir else {}
                tok_path = hf_hub_download(repo_id=self.model_id, filename="tokenizer.json", **kw)
                try:
                    model_path = hf_hub_download(repo_id=self.model_id, filename=self.onnx_filename, **kw)
                except Exception:
                    model_path = hf_hub_download(repo_id=self.model_id, filename="onnx/model_quantized.onnx", **kw)

                tok = Tokenizer.from_file(tok_path)
                tok.enable_truncation(max_length=self.max_length)
                tok.no_padding()
                pad_id = tok.token_to_id("[PAD]")
                if pad_id is None:
                    pad_id = tok.token_to_id("<pad>")
                if pad_id is None:
                    pad_id = 0

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.threads
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                # Prevent idle thread-pool spinning contention with the stage-1 ONNX embedder session
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

                sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
                input_names = {i.name for i in sess.get_inputs()}

                # Validate output rank/shape and warm up ONNX kernels BEFORE publishing is_ready=True
                self._input_names = input_names
                self._pad_id = int(pad_id)
                self._tokenizer = tok
                self._session = sess
                self._score_loaded("warmup query", ["warmup passage"])
                self._load_failed = False
                self._ready = True
            except Exception:
                self._ready = False
                self._load_failed = True
                self._session = None
                self._tokenizer = None
                raise

    def warmup(self) -> None:
        """Load ONNX session + tokenizer and validate/warm with one forward pass."""
        self._ensure_loaded(force_retry=True)

    def start_background_warmup(self) -> None:
        if self.is_ready or self._load_failed:
            return
        if self._warmup_thread is not None and self._warmup_thread.is_alive():
            return

        def _run() -> None:
            try:
                self._ensure_loaded(force_retry=False)
            except Exception:
                pass

        t = threading.Thread(target=_run, name="memd-onnx-reranker-warmup", daemon=True)
        self._warmup_thread = t
        t.start()

    def _score_loaded(self, query: str, passages: list[str]) -> list[float]:
        import numpy as np

        assert self._session is not None and self._tokenizer is not None
        pairs = [(query, p) for p in passages]
        raw_encs = self._tokenizer.encode_batch(pairs)
        lengths = [len(e.ids) for e in raw_encs]
        buckets = bucket_indices_by_length(lengths, max_batch_size=self.batch_size, max_span=24)

        out = [0.0] * len(passages)
        has_tti = "token_type_ids" in self._input_names
        pad_id = self._pad_id

        for b_idxs in buckets:
            b_len = max(lengths[i] for i in b_idxs)
            bn = len(b_idxs)
            input_ids = np.full((bn, b_len), pad_id, dtype=np.int64)
            attention_mask = np.zeros((bn, b_len), dtype=np.int64)
            type_ids = np.zeros((bn, b_len), dtype=np.int64) if has_tti else None
            for row_i, orig_i in enumerate(b_idxs):
                enc = raw_encs[orig_i]
                ln = len(enc.ids)
                input_ids[row_i, :ln] = enc.ids
                attention_mask[row_i, :ln] = enc.attention_mask
                if type_ids is not None:
                    type_ids[row_i, :ln] = enc.type_ids

            feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
            if type_ids is not None:
                feeds["token_type_ids"] = type_ids

            logits = self._session.run(None, feeds)[0]
            if logits.ndim == 2 and logits.shape[0] == bn and logits.shape[1] in (1, 2):
                scores = logits[:, 0] if logits.shape[1] == 1 else (logits[:, 1] - logits[:, 0])
            elif logits.ndim == 1 and logits.shape[0] == bn:
                scores = logits
            else:
                raise ValueError(
                    f"Unsupported cross-encoder ONNX output shape {tuple(logits.shape)} "
                    f"for batch size {bn} (expected (B, 1), (B, 2), or (B,))"
                )
            for row_i, orig_i in enumerate(b_idxs):
                out[orig_i] = float(scores[row_i])
        return out

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages or self._load_failed:
            return []
        if not self.is_ready:
            if self.defer_until_ready:
                return []
            try:
                self._ensure_loaded(force_retry=False)
            except Exception:
                return []
        if not self.is_ready:
            return []
        try:
            return self._score_loaded(query, passages)
        except Exception:
            return []
