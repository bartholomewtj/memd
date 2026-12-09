"""Optional local ONNX int8 dense vector index (plain SQLite BLOBs + in-RAM numpy cosine).

Supports overlapping section-aware chunk embeddings (`event_vector_chunks`) for long documents
so sections past the 512-token encoder window remain fully searchable and snippet-localized.
"""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Protocol

import numpy as np

from memd.context import find_newer_related_seqs
from memd.db import Database

CHUNK_TRIGGER_CHARS = 1050
CHUNK_TARGET_CHARS = 900
CHUNK_OVERLAP_CHARS = 220

_SECTION_BREAK_RE = re.compile(r"\n(?=#{1,4}\s)|\n\n+")

_CREATE_CHUNKS_DDL = """
CREATE TABLE IF NOT EXISTS event_vector_chunks (
    seq        INTEGER NOT NULL REFERENCES events(seq) ON DELETE CASCADE,
    chunk_idx  INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end   INTEGER NOT NULL,
    model_id   TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    scale      REAL NOT NULL,
    vec_i8     BLOB NOT NULL,
    PRIMARY KEY (seq, chunk_idx)
);
CREATE INDEX IF NOT EXISTS idx_evc_model ON event_vector_chunks(model_id, seq);
"""


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return float32 L2-normalized matrix of shape (len(texts), dim)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return float32 L2-normalized vector of shape (dim,)."""
        ...


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (mat / norms).astype(np.float32)


def quantize_i8(vec_f32: np.ndarray) -> tuple[bytes, float]:
    vec = l2_normalize(vec_f32.astype(np.float32))
    max_abs = float(np.max(np.abs(vec)))
    scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(vec / scale), -127, 127).astype(np.int8)
    return q.tobytes(), scale


def chunk_document(
    body: str,
    *,
    trigger_chars: int = CHUNK_TRIGGER_CHARS,
    target_chars: int = CHUNK_TARGET_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[tuple[int, int, str]]:
    """Split long documents on headings/paragraphs into overlapping spans [(char_start, char_end, text), ...]."""
    n = len(body)
    if n <= trigger_chars:
        return [(0, n, body)]

    # Split into paragraph/section atoms while preserving exact character offsets
    atoms: list[tuple[int, int]] = []
    last = 0
    for m in _SECTION_BREAK_RE.finditer(body):
        if m.start() > last:
            atoms.append((last, m.start()))
        last = m.end() if m.group(0).startswith("\n\n") else m.start() + 1
    if last < n:
        atoms.append((last, n))

    # Break any oversized single paragraph safely
    flat_atoms: list[tuple[int, int]] = []
    for a_start, a_end in atoms:
        if a_end - a_start <= target_chars:
            flat_atoms.append((a_start, a_end))
        else:
            pos = a_start
            step = max(200, target_chars - overlap_chars)
            while pos < a_end:
                end = min(a_end, pos + target_chars)
                flat_atoms.append((pos, end))
                if end >= a_end:
                    break
                pos += step

    chunks: list[tuple[int, int, str]] = []
    i = 0
    while i < len(flat_atoms):
        c_start = flat_atoms[i][0]
        c_end = flat_atoms[i][1]
        j = i + 1
        while j < len(flat_atoms) and (flat_atoms[j][1] - c_start) <= target_chars:
            # Prefer starting a fresh chunk on Markdown headings if current chunk is already substantial
            if (c_end - c_start) >= target_chars // 2 and body[flat_atoms[j][0] : flat_atoms[j][0] + 2] in ("# ", "##"):
                break
            c_end = flat_atoms[j][1]
            j += 1
        txt = body[c_start:c_end].strip()
        if txt:
            chunks.append((c_start, c_end, txt))
        if j >= len(flat_atoms):
            break
        # Step back slightly for overlap without getting stuck
        next_i = j
        while next_i > i + 1 and (c_end - flat_atoms[next_i - 1][0]) < overlap_chars:
            next_i -= 1
        i = next_i

    return chunks or [(0, n, body)]


def _doc_header_prefix(subject: str | None, tags: str | None, body: str) -> str:
    first_line = body.lstrip().splitlines()[0].strip()[:120] if body.strip() else ""
    parts = [p for p in (subject or "", tags or "", first_line if first_line.startswith("#") else "") if p]
    return " ".join(parts).strip()


class OnnxBgeSmallEmbedder:
    """100% local ONNX BAAI/bge-small-en-v1.5 (384-dim) via onnxruntime + tokenizers."""

    DEFAULT_REPO = "Xenova/bge-small-en-v1.5"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
    min_cosine = 0.58
    abstention_cosine = 0.60

    def __init__(self, *, model_id: str = DEFAULT_REPO, cache_dir: Path | None = None) -> None:
        self.model_id = model_id
        self.dim = 384
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    def warmup(self) -> None:
        """Pre-load ONNX session + tokenizer and prime a single dummy forward pass."""
        self._ensure_loaded()
        self._encode_batch(["warmup"])

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            kw = {"cache_dir": str(self.cache_dir)} if self.cache_dir else {}
            tok_path = hf_hub_download(repo_id=self.model_id, filename="tokenizer.json", **kw)
            try:
                model_path = hf_hub_download(repo_id=self.model_id, filename="onnx/model_quantized.onnx", **kw)
            except Exception:
                model_path = hf_hub_download(repo_id=self.model_id, filename="onnx/model.onnx", **kw)

            tok = Tokenizer.from_file(tok_path)
            tok.enable_truncation(max_length=512)
            tok.enable_padding(pad_id=0, pad_token="[PAD]")
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.inter_op_num_threads = 1
            self._tokenizer = tok
            self._session = ort.InferenceSession(model_path, sess_opts, providers=["CPUExecutionProvider"])

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._session is not None
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        all_vecs: list[np.ndarray] = []
        batch_size = 32
        input_names = {i.name for i in self._session.get_inputs()}

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encs = self._tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            outputs = self._session.run(None, feeds)
            # BGE uses CLS token pooling (index 0) + L2 normalization
            cls_emb = outputs[0][:, 0, :]
            all_vecs.append(l2_normalize(cls_emb))

        return np.vstack(all_vecs)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode_batch(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_batch([self.QUERY_PREFIX + text])[0]


class VectorIndex:
    """In-RAM pre-filtered exact int8 cosine matrix over single-event + multi-chunk SQLite BLOBs."""

    def __init__(self, db: Database, embedder: Embedder, *, query_cache_size: int = 512) -> None:
        self.db = db
        self.embedder = embedder
        self._lock = threading.RLock()
        self._reload_lock = threading.Lock()
        self._seqs = np.zeros((0,), dtype=np.int64)
        self._char_starts = np.zeros((0,), dtype=np.int32)
        self._char_ends = np.zeros((0,), dtype=np.int32)
        self._mat_i8 = np.zeros((0, embedder.dim), dtype=np.int8)
        self._mat_f32 = np.zeros((0, embedder.dim), dtype=np.float32)
        self._scales = np.zeros((0,), dtype=np.float32)
        self._seq_to_idxs: dict[int, list[int]] = {}
        self._scope_to_mask: dict[str, np.ndarray] = {}
        self._kind_np = np.zeros((0,), dtype=object)
        self._trust_np = np.zeros((0,), dtype=object)
        self._ts_np = np.zeros((0,), dtype=object)
        self._vec_snapshot: tuple[int, int, int, int, int] | None = None
        self._last_checked_sig: tuple[int, int, int, int, int] | None = None
        self._has_chunks_table: bool = False
        self._shared_hashes_cache: tuple[tuple[int, int, int, int, int], set[bytes]] | None = None
        self._shared_facts_cache: tuple[tuple[int, int, int, int, int], set[tuple[str, str]]] | None = None
        self._newer_rel_cache: dict[tuple[tuple[int, int, int, int, int], str, str, int], list[int]] = {}
        self._centered_cache: dict[tuple[tuple[int, int, int, int, int], tuple[str, ...], float], tuple | None] = {}
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._query_cache_size = query_cache_size
        self._warmup_thread: threading.Thread | None = None
        self._fact_cache: dict[tuple[str, str, str], np.ndarray] = {}

    @property
    def is_ready(self) -> bool:
        return bool(getattr(self.embedder, "is_loaded", True))

    def warmup(self) -> None:
        fn = getattr(self.embedder, "warmup", None)
        if callable(fn):
            fn()
        else:
            self.embedder.embed_query("warmup")
        # Pre-warm active L0 fact vector cache so first mem_search has zero cold fact-embedding spike
        try:
            ro = self.db.open_ro()
            try:
                frows = ro.execute(
                    """
                    SELECT f.scope, f.key, f.value_json,
                           coalesce(pe.subject, e.subject, '') AS ev_subject,
                           coalesce(pe.body, e.body, '') AS ev_body
                    FROM facts f
                    LEFT JOIN events e ON e.seq = f.asserted_seq AND e.redacted_at IS NULL
                    LEFT JOIN events pe ON pe.seq = e.parent_seq AND pe.redacted_at IS NULL
                    WHERE f.deleted_at_ts IS NULL
                    """
                ).fetchall()
            finally:
                ro.close()
            if frows:
                self.score_facts(
                    "warmup",
                    [
                        (str(r["scope"]), str(r["key"]), str(r["value_json"]), f"{r['ev_subject']} {r['ev_body']}")
                        for r in frows
                    ],
                )
        except Exception:
            pass

    def start_background_warmup(self) -> None:
        if self.is_ready:
            return
        if self._warmup_thread is not None and self._warmup_thread.is_alive():
            return

        def _run() -> None:
            try:
                self.warmup()
            except Exception:
                pass

        t = threading.Thread(target=_run, name="memd-onnx-warmup", daemon=True)
        self._warmup_thread = t
        t.start()

    def _ensure_chunks_table(self) -> None:
        with self.db.write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS event_vector_chunks (
                    seq        INTEGER NOT NULL REFERENCES events(seq) ON DELETE CASCADE,
                    chunk_idx  INTEGER NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end   INTEGER NOT NULL,
                    model_id   TEXT NOT NULL,
                    dim        INTEGER NOT NULL,
                    scale      REAL NOT NULL,
                    vec_i8     BLOB NOT NULL,
                    PRIMARY KEY (seq, chunk_idx)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_evc_model ON event_vector_chunks(model_id, seq)")

    def _current_db_sig(self) -> tuple[int, int, int, int, int]:
        """O(1) (~0.04ms) signature combining in-process write_epoch and DB/WAL file stats."""
        db_p = self.db.config.db_path
        try:
            st_db = os.stat(db_p)
            db_m, db_s = st_db.st_mtime_ns, st_db.st_size
        except OSError:
            db_m, db_s = 0, 0
        wal_p = db_p.with_name(db_p.name + "-wal")
        try:
            st_w = os.stat(wal_p)
            w_m, w_s = st_w.st_mtime_ns, st_w.st_size
        except OSError:
            w_m, w_s = 0, 0
        return (int(getattr(self.db, "write_epoch", 0)), db_m, db_s, w_m, w_s)

    def _read_vec_snapshot(self, ro) -> tuple[tuple[int, int, int, int, int], bool]:
        """Return DB vector/redaction state tuple + whether event_vector_chunks exists (atomic read snapshot)."""
        started_tx = False
        if not ro.in_transaction:
            ro.execute("BEGIN")
            started_tx = True
        try:
            has_chunks = self._has_chunks_table
            if not has_chunks:
                has_chunks = (
                    ro.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='event_vector_chunks'"
                    ).fetchone()
                    is not None
                )
                if has_chunks:
                    self._has_chunks_table = True
            ev_total = int(ro.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            ev_active = int(ro.execute("SELECT COUNT(*) FROM events WHERE redacted_at IS NULL").fetchone()[0])
            ev_redacted = max(0, ev_total - ev_active)
            vrow = ro.execute(
                "SELECT COALESCE(MAX(seq), 0), COUNT(*) FROM event_vectors WHERE model_id = ?",
                (self.embedder.model_id,),
            ).fetchone()
            max_vec_seq, vec_count = int(vrow[0]), int(vrow[1])
            chunk_count = (
                int(
                    ro.execute(
                        "SELECT COUNT(*) FROM event_vector_chunks WHERE model_id = ?",
                        (self.embedder.model_id,),
                    ).fetchone()[0]
                )
                if has_chunks
                else 0
            )
            return (ev_total, ev_redacted, max_vec_seq, vec_count, chunk_count), has_chunks
        finally:
            if started_tx:
                try:
                    ro.rollback()
                except Exception:
                    pass

    def sync_and_get_version(self, ro) -> tuple[int, int, int, int, int] | None:
        """O(1) steady-state freshness check + cache version key; auto-reloads vectors if redactions/purges/writes occurred.

        Returns None if a concurrent write raced mid-check so callers bypass caching for that single call.
        """
        sig = self._current_db_sig()
        with self._lock:
            if self._last_checked_sig == sig and self._vec_snapshot is not None:
                return sig

        with self._reload_lock:
            sig = self._current_db_sig()
            with self._lock:
                if self._last_checked_sig == sig and self._vec_snapshot is not None:
                    return sig
            snap, _ = self._read_vec_snapshot(ro)
            sig_after = self._current_db_sig()
            stable_sig = sig if sig == sig_after else None
            with self._lock:
                prev = self._vec_snapshot
                if prev is None:
                    if snap[3] == 0 and snap[4] == 0:
                        self._vec_snapshot = snap
                        self._last_checked_sig = stable_sig
                        return stable_sig
                    needs_reload = True
                else:
                    needs_reload = (
                        snap[0] < prev[0]
                        or snap[1] != prev[1]
                        or snap[2] != prev[2]
                        or snap[3] != prev[3]
                        or snap[4] != prev[4]
                    )
                if not needs_reload:
                    self._vec_snapshot = snap
                    self._last_checked_sig = stable_sig
                    return stable_sig
            _, loaded_sig = self._load_from_db_locked()
            return loaded_sig

    def sync_if_stale(self, ro) -> bool:
        """Auto-reload RAM vectors/masks if redactions, purges, or external vector writes occurred."""
        before = self._vec_snapshot
        self.sync_and_get_version(ro)
        return self._vec_snapshot != before

    def get_shared_body_hashes_cached(
        self, ro, cache_ver: tuple[int, int, int, int, int]
    ) -> set[bytes]:
        with self._lock:
            if self._shared_hashes_cache is not None and self._shared_hashes_cache[0] == cache_ver:
                return self._shared_hashes_cache[1]
        hashes = {
            bytes(r["body_sha256"])
            for r in ro.execute(
                """
                SELECT e.body_sha256
                FROM events e
                JOIN scopes s ON s.scope = e.scope
                WHERE s.visibility = 'private' AND e.redacted_at IS NULL
                  AND e.kind IN ('doc', 'decision', 'note') AND e.trust IN ('agent', 'user')
                GROUP BY e.body_sha256 HAVING COUNT(DISTINCT e.scope) >= 2
                """
            ).fetchall()
        }
        with self._lock:
            self._shared_hashes_cache = (cache_ver, hashes)
        return hashes

    def get_shared_fact_kv_cached(
        self, ro, cache_ver: tuple[int, int, int, int, int]
    ) -> set[tuple[str, str]]:
        with self._lock:
            if self._shared_facts_cache is not None and self._shared_facts_cache[0] == cache_ver:
                return self._shared_facts_cache[1]
        kv = {
            (str(r["key"]), str(r["value_json"]))
            for r in ro.execute(
                """
                SELECT f.key, f.value_json
                FROM facts f
                JOIN scopes s ON s.scope = f.scope
                WHERE s.visibility = 'private' AND f.deleted_at_ts IS NULL
                GROUP BY f.key, f.value_json HAVING COUNT(DISTINCT f.scope) >= 2
                """
            ).fetchall()
        }
        with self._lock:
            self._shared_facts_cache = (cache_ver, kv)
        return kv

    def get_newer_related_cached(
        self,
        ro,
        cache_ver: tuple[int, int, int, int, int],
        scope: str,
        key: str,
        asserted_seq: int,
    ) -> list[int]:
        ck = (cache_ver, scope, key, asserted_seq)
        with self._lock:
            hit = self._newer_rel_cache.get(ck)
            if hit is not None:
                return hit
        res = find_newer_related_seqs(ro, scope, key, asserted_seq)
        with self._lock:
            if len(self._newer_rel_cache) > 4096:
                self._newer_rel_cache.clear()
            self._newer_rel_cache[ck] = res
        return res

    def load_from_db(self) -> int:
        with self._reload_lock:
            n, _ = self._load_from_db_locked()
            return n

    def _load_from_db_locked(self) -> tuple[int, tuple[int, int, int, int, int] | None]:
        """Caller MUST hold self._reload_lock; serializes reloads so stale snapshots can never clobber newer state."""
        sig_before = self._current_db_sig()
        ro = self.db.open_ro()
        try:
            ro.execute("BEGIN")
            snap, has_chunks = self._read_vec_snapshot(ro)
            chunk_rows = []
            chunked_seqs: set[int] = set()
            if has_chunks:
                chunk_rows = ro.execute(
                    """
                    SELECT c.seq, c.char_start, c.char_end, c.scale, c.vec_i8,
                           e.scope, e.kind, e.trust, e.ts
                    FROM event_vector_chunks c
                    JOIN events e ON e.seq = c.seq
                    WHERE e.redacted_at IS NULL AND c.model_id = ?
                    ORDER BY c.seq ASC, c.chunk_idx ASC
                    """,
                    (self.embedder.model_id,),
                ).fetchall()
                chunked_seqs = {int(r["seq"]) for r in chunk_rows}

            base_rows = ro.execute(
                """
                SELECT v.seq, v.scale, v.vec_i8,
                       e.scope, e.kind, e.trust, e.ts
                FROM event_vectors v
                JOIN events e ON e.seq = v.seq
                WHERE e.redacted_at IS NULL AND v.model_id = ?
                ORDER BY v.seq ASC
                """,
                (self.embedder.model_id,),
            ).fetchall()
        finally:
            try:
                ro.rollback()
            except Exception:
                pass
            ro.close()

        sig_after = self._current_db_sig()
        stable_sig = sig_before if sig_before == sig_after else None

        seqs_list: list[int] = []
        starts_list: list[int] = []
        ends_list: list[int] = []
        scales_list: list[float] = []
        vecs_list: list[np.ndarray] = []
        scopes_list: list[str] = []
        kinds_list: list[str] = []
        trusts_list: list[str] = []
        ts_list: list[str] = []

        for r in chunk_rows:
            seqs_list.append(int(r["seq"]))
            starts_list.append(int(r["char_start"]))
            ends_list.append(int(r["char_end"]))
            scales_list.append(float(r["scale"]))
            vecs_list.append(np.frombuffer(r["vec_i8"], dtype=np.int8))
            scopes_list.append(str(r["scope"]))
            kinds_list.append(str(r["kind"]))
            trusts_list.append(str(r["trust"]))
            ts_list.append(str(r["ts"]))

        for r in base_rows:
            s = int(r["seq"])
            if s in chunked_seqs:
                continue
            seqs_list.append(s)
            starts_list.append(0)
            ends_list.append(0)
            scales_list.append(float(r["scale"]))
            vecs_list.append(np.frombuffer(r["vec_i8"], dtype=np.int8))
            scopes_list.append(str(r["scope"]))
            kinds_list.append(str(r["kind"]))
            trusts_list.append(str(r["trust"]))
            ts_list.append(str(r["ts"]))

        with self._lock:
            self._vec_snapshot = snap
            self._last_checked_sig = stable_sig
            self._shared_hashes_cache = None
            self._shared_facts_cache = None
            self._newer_rel_cache.clear()
            self._centered_cache.clear()
            if not seqs_list:
                self._seqs = np.zeros((0,), dtype=np.int64)
                self._char_starts = np.zeros((0,), dtype=np.int32)
                self._char_ends = np.zeros((0,), dtype=np.int32)
                self._mat_i8 = np.zeros((0, self.embedder.dim), dtype=np.int8)
                self._mat_f32 = np.zeros((0, self.embedder.dim), dtype=np.float32)
                self._scales = np.zeros((0,), dtype=np.float32)
                self._seq_to_idxs = {}
                self._scope_to_mask = {}
                self._kind_np = np.zeros((0,), dtype=object)
                self._trust_np = np.zeros((0,), dtype=object)
                self._ts_np = np.zeros((0,), dtype=object)
                return 0, stable_sig

            seqs = np.array(seqs_list, dtype=np.int64)
            starts = np.array(starts_list, dtype=np.int32)
            ends = np.array(ends_list, dtype=np.int32)
            scales = np.array(scales_list, dtype=np.float32)
            mat = np.vstack(vecs_list)
            mat_f32 = mat.astype(np.float32) * scales[:, None]
            norms = np.linalg.norm(mat_f32, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            mat_f32 = (mat_f32 / norms).astype(np.float32)

            n = len(seqs_list)
            seq_map: dict[int, list[int]] = {}
            scope_indices: dict[str, list[int]] = {}
            for i, s in enumerate(seqs_list):
                seq_map.setdefault(s, []).append(i)
                scope_indices.setdefault(scopes_list[i], []).append(i)

            scope_masks: dict[str, np.ndarray] = {}
            for sc, idxs in scope_indices.items():
                mask = np.zeros(n, dtype=bool)
                mask[idxs] = True
                scope_masks[sc] = mask

            self._seqs = seqs
            self._char_starts = starts
            self._char_ends = ends
            self._mat_i8 = mat
            self._mat_f32 = mat_f32
            self._scales = scales
            self._seq_to_idxs = seq_map
            self._scope_to_mask = scope_masks
            self._kind_np = np.array(kinds_list, dtype=object)
            self._trust_np = np.array(trusts_list, dtype=object)
            self._ts_np = np.array(ts_list, dtype=object)
            return len(seq_map), stable_sig

    def _index_event_rows(self, rows: list) -> int:
        if not rows:
            return 0
        self._ensure_chunks_table()

        base_targets: list[tuple[int, str]] = []
        chunk_targets: list[tuple[int, int, int, int, str]] = []

        for r in rows:
            seq = int(r["seq"])
            subj = r["subject"]
            tags = r["tags"]
            body = str(r["body"])
            chunks = chunk_document(body)
            if len(chunks) == 1:
                text = f"{subj or ''} {tags or ''}\n{body}".strip()
                base_targets.append((seq, text))
            else:
                hdr = _doc_header_prefix(subj, tags, body)
                for c_idx, (cs, ce, c_txt) in enumerate(chunks):
                    full_chunk = f"{hdr}\n{c_txt}".strip() if hdr else c_txt
                    chunk_targets.append((seq, c_idx, cs, ce, full_chunk))
                # Also store chunk 0 in event_vectors for schema/backwards-compat queries
                base_targets.append((seq, chunk_targets[-len(chunks)][4]))

        all_texts = [t[1] for t in base_targets] + [t[4] for t in chunk_targets]
        all_embs = self.embedder.embed_documents(all_texts) if all_texts else np.zeros((0, self.embedder.dim), dtype=np.float32)
        base_embs = all_embs[: len(base_targets)]
        chunk_embs = all_embs[len(base_targets) :]

        with self.db.write_tx() as conn:
            for (seq, _), vec in zip(base_targets, base_embs):
                qbytes, scale = quantize_i8(vec)
                conn.execute(
                    """
                    INSERT INTO event_vectors(seq, model_id, dim, scale, vec_i8)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(seq) DO UPDATE SET
                        model_id = excluded.model_id,
                        dim = excluded.dim,
                        scale = excluded.scale,
                        vec_i8 = excluded.vec_i8
                    """,
                    (seq, self.embedder.model_id, int(vec.shape[0]), scale, qbytes),
                )
            for (seq, c_idx, cs, ce, _), vec in zip(chunk_targets, chunk_embs):
                qbytes, scale = quantize_i8(vec)
                conn.execute(
                    """
                    INSERT INTO event_vector_chunks(seq, chunk_idx, char_start, char_end, model_id, dim, scale, vec_i8)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(seq, chunk_idx) DO UPDATE SET
                        char_start = excluded.char_start,
                        char_end = excluded.char_end,
                        model_id = excluded.model_id,
                        dim = excluded.dim,
                        scale = excluded.scale,
                        vec_i8 = excluded.vec_i8
                    """,
                    (seq, c_idx, cs, ce, self.embedder.model_id, int(vec.shape[0]), scale, qbytes),
                )
        return len(rows)

    def index_missing(self, *, kinds: tuple[str, ...] = ("note", "decision", "episode", "doc", "turn")) -> int:
        """Embed all non-redacted events missing from event_vectors AND chunk any long unchunked events."""
        self._ensure_chunks_table()
        ro = self.db.open_ro()
        try:
            ph = ",".join("?" for _ in kinds)
            rows = ro.execute(
                f"""
                SELECT e.seq, e.subject, e.tags, e.body
                FROM events e
                LEFT JOIN event_vectors v ON v.seq = e.seq AND v.model_id = ?
                LEFT JOIN event_vector_chunks c ON c.seq = e.seq AND c.chunk_idx = 0 AND c.model_id = ?
                WHERE e.redacted_at IS NULL
                  AND e.kind IN ({ph})
                  AND (v.seq IS NULL OR (length(e.body) > ? AND c.seq IS NULL))
                ORDER BY e.seq ASC
                """,
                (self.embedder.model_id, self.embedder.model_id, *kinds, CHUNK_TRIGGER_CHARS),
            ).fetchall()
        finally:
            ro.close()

        if not rows:
            self.load_from_db()
            return 0

        indexed = self._index_event_rows(rows)
        self.load_from_db()
        return indexed

    def index_seq(self, seq: int) -> None:
        ro = self.db.open_ro()
        try:
            row = ro.execute(
                "SELECT seq, subject, tags, body, redacted_at FROM events WHERE seq = ?",
                (seq,),
            ).fetchone()
        finally:
            ro.close()
        if row is None or row["redacted_at"] is not None:
            return
        self._index_event_rows([row])
        self.load_from_db()

    def _embed_query_cached(self, query: str) -> np.ndarray:
        with self._lock:
            cached = self._query_cache.get(query)
            if cached is not None:
                self._query_cache.move_to_end(query)
                return cached
        vec = l2_normalize(self.embedder.embed_query(query))
        with self._lock:
            self._query_cache[query] = vec
            if len(self._query_cache) > self._query_cache_size:
                self._query_cache.popitem(last=False)
        return vec

    def search_fast(
        self,
        query: str,
        *,
        scopes: list[str],
        kinds: list[str] | None,
        since_iso: str | None,
        until_iso: str | None,
        include_untrusted: bool,
        top_k: int = 160,
        ro: object | None = None,
    ) -> tuple[list[tuple[int, float, int, int]], dict[str, float], np.ndarray]:
        """Pre-scaled numpy-masked cosine search returning (hits, dist_stats, qvec).

        Enforces scope/kind/trust/time filters strictly inside the allowed subset before scoring,
        so dist_stats never leaks out-of-scope corpus statistics.
        """
        if ro is not None:
            self.sync_if_stale(ro)
        qvec = self._embed_query_cached(query)
        empty_stats = {"med": 0.0, "std": 0.05, "p90": 0.0, "n": 0}
        with self._lock:
            n = len(self._seqs)
            if n == 0 or not scopes:
                return [], empty_stats, qvec

            if len(scopes) == 1:
                sm = self._scope_to_mask.get(scopes[0])
                if sm is None:
                    return [], empty_stats, qvec
                mask = sm.copy()
            else:
                mask = np.zeros(n, dtype=bool)
                for sc in scopes:
                    sm = self._scope_to_mask.get(sc)
                    if sm is not None:
                        mask |= sm

            if not include_untrusted:
                mask &= (self._trust_np == "agent") | (self._trust_np == "user")
            if kinds:
                km = np.zeros(n, dtype=bool)
                for kd in kinds:
                    km |= self._kind_np == kd
                mask &= km
            else:
                mask &= ~(
                    (self._kind_np == "assert")
                    | (self._kind_np == "pin")
                    | (self._kind_np == "resolve")
                    | (self._kind_np == "retract")
                )
            if since_iso:
                mask &= self._ts_np >= since_iso
            if until_iso:
                mask &= self._ts_np <= until_iso

            idx_arr = np.flatnonzero(mask)
            if len(idx_arr) == 0:
                return [], empty_stats, qvec

            if len(idx_arr) == n:
                scores = self._mat_f32 @ qvec
                sub_seqs = self._seqs
                sub_starts = self._char_starts
                sub_ends = self._char_ends
            else:
                scores = self._mat_f32[idx_arr] @ qvec
                sub_seqs = self._seqs[idx_arr]
                sub_starts = self._char_starts[idx_arr]
                sub_ends = self._char_ends[idx_arr]

            med = float(np.median(scores))
            std = float(np.std(scores)) if len(scores) >= 4 else 0.05
            p90 = float(np.percentile(scores, 90)) if len(scores) >= 5 else med
            stats = {"med": med, "std": max(std, 0.025), "p90": p90, "n": int(len(scores))}

            take = min(len(scores), max(top_k * 3, 400))
            if take < len(scores):
                part = np.argpartition(scores, -take)[-take:]
                top_order = part[np.argsort(scores[part])[::-1]]
            else:
                top_order = np.argsort(scores)[::-1]

            best_by_seq: dict[int, tuple[float, int, int]] = {}
            for i in top_order.tolist():
                s = int(sub_seqs[i])
                if s not in best_by_seq:
                    best_by_seq[s] = (float(scores[i]), int(sub_starts[i]), int(sub_ends[i]))
                    if len(best_by_seq) >= top_k:
                        break

            ranked = [(s, v[0], v[1], v[2]) for s, v in best_by_seq.items()]
            return ranked, stats, qvec

    def _get_scope_centered_bundle_locked(
        self,
        cache_ver: tuple[int, int, int, int, int] | None,
        scopes: list[str],
        alpha: float,
        min_n: int,
    ) -> tuple | None:
        """Zero-copy algebraic per-scope corpus-mean centering bundle (caller holds self._lock).

        Strictly computes mean vector `mu` ONLY over rows belonging to allowed `scopes` so
        corpus statistics never leak across scope or public_repo boundaries.
        """
        n_all = len(self._seqs)
        if n_all < min_n or not scopes or alpha <= 0.0:
            return None

        ck = (cache_ver, tuple(sorted(scopes)), round(alpha, 3)) if cache_ver is not None else None
        if ck is not None and ck in self._centered_cache:
            return self._centered_cache[ck]

        if len(scopes) == 1:
            sm = self._scope_to_mask.get(scopes[0])
            if sm is None:
                if ck is not None:
                    self._centered_cache[ck] = None
                return None
            n_sc = int(sm.sum())
            if n_sc < min_n:
                if ck is not None:
                    self._centered_cache[ck] = None
                return None
            all_rows = n_sc == n_all
            mask = sm
        else:
            mask = np.zeros((n_all,), dtype=bool)
            for sc in scopes:
                sm = self._scope_to_mask.get(sc)
                if sm is not None:
                    mask |= sm
            n_sc = int(mask.sum())
            if n_sc < min_n:
                if ck is not None:
                    self._centered_cache[ck] = None
                return None
            all_rows = n_sc == n_all

        if all_rows:
            raw_sub = self._mat_f32
            sub_indices: np.ndarray | None = None
            sub_seqs = self._seqs
            sub_starts = self._char_starts
            sub_ends = self._char_ends
            t_sub = self._trust_np
            k_sub = self._kind_np
        else:
            sub_indices = np.flatnonzero(mask)
            raw_sub = self._mat_f32[sub_indices]
            sub_seqs = self._seqs[sub_indices]
            sub_starts = self._char_starts[sub_indices]
            sub_ends = self._char_ends[sub_indices]
            t_sub = self._trust_np[sub_indices]
            k_sub = self._kind_np[sub_indices]

        mu = raw_sub.mean(axis=0).astype(np.float32)
        mu_norm2 = float(mu @ mu)
        dots_mu = raw_sub @ mu
        inv_c_norms = (
            1.0 / np.sqrt(np.maximum(1e-12, 1.0 - 2.0 * alpha * dots_mu + (alpha * alpha) * mu_norm2))
        ).astype(np.float32)

        default_valid = (
            ((t_sub == "agent") | (t_sub == "user"))
            & (k_sub != "assert")
            & (k_sub != "pin")
            & (k_sub != "resolve")
            & (k_sub != "retract")
        )
        seq_to_first: dict[int, int] = {}
        for li, s in enumerate(sub_seqs.tolist()):
            if s not in seq_to_first:
                seq_to_first[s] = li

        bundle = (raw_sub, inv_c_norms, mu, sub_indices, sub_seqs, seq_to_first, default_valid, sub_starts, sub_ends)
        if ck is not None:
            if len(self._centered_cache) > 64:
                self._centered_cache.clear()
            self._centered_cache[ck] = bundle
        return bundle

    def get_scope_centered_bundle(
        self,
        cache_ver: tuple[int, int, int, int, int] | None,
        scopes: list[str],
        *,
        alpha: float = 0.85,
        min_n: int = 120,
    ) -> tuple | None:
        """Thread-safe accessor for per-scope zero-copy corpus-mean centering bundle."""
        with self._lock:
            return self._get_scope_centered_bundle_locked(cache_ver, scopes, alpha, min_n)

    def search_centered_fast(
        self,
        query: str,
        *,
        scopes: list[str],
        kinds: list[str] | None,
        since_iso: str | None,
        until_iso: str | None,
        include_untrusted: bool,
        top_k: int = 100,
        cache_ver: tuple[int, int, int, int, int] | None = None,
        alpha: float = 0.85,
        min_n: int = 120,
    ) -> tuple[list[tuple[int, float, int, int]], dict[str, float], np.ndarray, np.ndarray | None, tuple | None]:
        """Single-pass 2-column BLAS search ranking by per-scope centered cosine while returning calibrated RAW cosines.

        Falls back automatically to `search_fast()` when allowed scope count < `min_n`.
        """
        qvec = self._embed_query_cached(query)
        empty_stats = {"med": 0.0, "std": 0.05, "p90": 0.0, "n": 0}
        with self._lock:
            bundle = self._get_scope_centered_bundle_locked(cache_ver, scopes, alpha, min_n)
            if bundle is None:
                ranked, stats, qv = self.search_fast(
                    query,
                    scopes=scopes,
                    kinds=kinds,
                    since_iso=since_iso,
                    until_iso=until_iso,
                    include_untrusted=include_untrusted,
                    top_k=top_k,
                )
                return ranked, stats, qv, None, None

            raw_sub, inv_c_norms, mu, sub_indices, sub_seqs, _, default_valid, sub_starts, sub_ends = bundle
            if not include_untrusted and not kinds and not since_iso and not until_iso:
                valid = default_valid
            else:
                n_sub = len(sub_seqs)
                valid = np.ones((n_sub,), dtype=bool)
                t_sub = self._trust_np if sub_indices is None else self._trust_np[sub_indices]
                k_sub = self._kind_np if sub_indices is None else self._kind_np[sub_indices]
                ts_sub = self._ts_np if sub_indices is None else self._ts_np[sub_indices]
                if not include_untrusted:
                    valid &= (t_sub == "agent") | (t_sub == "user")
                if kinds:
                    k_ok = np.zeros((n_sub,), dtype=bool)
                    for kd in kinds:
                        k_ok |= k_sub == kd
                    valid &= k_ok
                else:
                    valid &= (
                        (k_sub != "assert")
                        & (k_sub != "pin")
                        & (k_sub != "resolve")
                        & (k_sub != "retract")
                    )
                if since_iso:
                    valid &= ts_sub >= since_iso
                if until_iso:
                    valid &= ts_sub <= until_iso

            if not valid.any():
                return [], empty_stats, qvec, None, bundle

            qc = qvec - alpha * mu
            qn = float(np.linalg.norm(qc))
            if qn > 1e-6:
                qc = (qc / qn).astype(np.float32)

            q_pair = np.column_stack((qvec, qc))
            dots_pair = raw_sub @ q_pair
            raw_sims_all = dots_pair[:, 0]
            c_sims = (dots_pair[:, 1] - alpha * float(mu @ qc)) * inv_c_norms

            all_valid = bool(valid.all())
            valid_raw = raw_sims_all if all_valid else raw_sims_all[valid]
            med = float(np.median(valid_raw))
            std = float(np.std(valid_raw)) if valid_raw.size >= 4 else 0.05
            p90 = float(np.percentile(valid_raw, 90)) if valid_raw.size >= 5 else med
            stats = {
                "med": med,
                "std": max(std, 0.03),
                "p90": p90,
                "n": int(valid_raw.size),
                "max_raw": float(valid_raw.max()),
            }

            rank_arr = c_sims if all_valid else np.where(valid, c_sims, -9.0)
            k_take = min(max(top_k * 2, 220), len(rank_arr))
            if k_take < len(rank_arr):
                cidx = np.argpartition(-rank_arr, k_take - 1)[:k_take]
                cidx = cidx[np.argsort(-rank_arr[cidx])]
            else:
                cidx = np.argsort(-rank_arr)

            seen_s: set[int] = set()
            ranked_out: list[tuple[int, float, int, int]] = []
            for li in cidx.tolist():
                if not valid[li]:
                    continue
                s_i = int(sub_seqs[li])
                if s_i in seen_s:
                    continue
                seen_s.add(s_i)
                ranked_out.append((s_i, float(raw_sims_all[li]), int(sub_starts[li]), int(sub_ends[li])))
                if len(ranked_out) >= top_k:
                    break

            return ranked_out, stats, qvec, qc, bundle

    def search_with_spans(
        self,
        query: str,
        *,
        allowed_seqs: set[int],
        top_k: int = 40,
    ) -> list[tuple[int, float, int, int]]:
        """Pre-filtered exact chunk-max cosine over allowed_seqs; returns [(seq, cosine, char_start, char_end), ...]."""
        if not allowed_seqs:
            return []
        qvec = self._embed_query_cached(query)
        with self._lock:
            if len(self._seqs) == 0:
                return []
            idxs: list[int] = []
            for s in allowed_seqs:
                mapped = self._seq_to_idxs.get(s)
                if mapped:
                    idxs.extend(mapped)
            if not idxs:
                return []
            idx_arr = np.array(idxs, dtype=np.int64)
            scores = self._mat_f32[idx_arr] @ qvec
            sub_seqs = self._seqs[idx_arr]
            sub_starts = self._char_starts[idx_arr]
            sub_ends = self._char_ends[idx_arr]

        # Collapse multiple chunks per seq using max cosine, preserving winning (char_start, char_end)
        best_by_seq: dict[int, tuple[float, int, int]] = {}
        for i in range(len(scores)):
            s = int(sub_seqs[i])
            sc = float(scores[i])
            prev = best_by_seq.get(s)
            if prev is None or sc > prev[0]:
                best_by_seq[s] = (sc, int(sub_starts[i]), int(sub_ends[i]))

        ranked = sorted(
            ((s, val[0], val[1], val[2]) for s, val in best_by_seq.items()),
            key=lambda x: (-x[1], -x[0]),
        )
        return ranked[:top_k]

    def search(
        self,
        query: str,
        *,
        allowed_seqs: set[int],
        top_k: int = 40,
    ) -> list[tuple[int, float]]:
        """Pre-filtered exact cosine over allowed_seqs; returns [(seq, cosine_score), ...]."""
        return [(s, sc) for s, sc, _, _ in self.search_with_spans(query, allowed_seqs=allowed_seqs, top_k=top_k)]

    def score_facts(
        self,
        query: str,
        facts: list[tuple[str, str, str, str]],
    ) -> dict[tuple[str, str], float]:
        """Semantically score active L0 facts [(scope, key, value_json, context_text), ...] against query.

        Caches fact embeddings in RAM keyed by (scope, key, value_json) so steady-state cost is < 0.1ms.
        """
        if not facts:
            return {}
        qvec = self._embed_query_cached(query)
        missing_keys: list[tuple[str, str, str]] = []
        missing_texts: list[str] = []
        with self._lock:
            for sc, k, vj, ctx in facts:
                ck = (sc, k, vj)
                if ck not in self._fact_cache:
                    missing_keys.append(ck)
                    readable_k = k.replace(".", " ").replace("_", " ").replace("-", " ")
                    missing_texts.append(f"{readable_k} ({k}) = {vj}. {ctx[:220]}".strip())

        if missing_texts:
            embs = self.embedder.embed_documents(missing_texts)
            with self._lock:
                for ck, vec in zip(missing_keys, embs):
                    self._fact_cache[ck] = l2_normalize(vec)

        out: dict[tuple[str, str], float] = {}
        with self._lock:
            for sc, k, vj, _ in facts:
                vec = self._fact_cache.get((sc, k, vj))
                if vec is not None:
                    out[(sc, k)] = float(np.dot(vec, qvec))
        return out

    def get_unit_vectors(self, seqs: list[int], best_spans: dict[int, tuple[int, int]] | None = None) -> dict[int, np.ndarray]:
        """Return dequantized float32 unit vectors for a small set of candidate seqs (used for MMR diversity)."""
        out: dict[int, np.ndarray] = {}
        with self._lock:
            for s in seqs:
                mapped = self._seq_to_idxs.get(s)
                if not mapped:
                    continue
                chosen = mapped[0]
                if best_spans and s in best_spans and len(mapped) > 1:
                    cs, ce = best_spans[s]
                    for idx in mapped:
                        if int(self._char_starts[idx]) == cs and int(self._char_ends[idx]) == ce:
                            chosen = idx
                            break
                out[s] = self._mat_f32[chosen]
        return out
