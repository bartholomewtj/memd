"""Profile-isolated path & runtime configuration for memd."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MemdConfig:
    home: Path
    tokens_dir: Path
    secrets_dir: Path
    host: str = "127.0.0.1"
    port: int = 8795
    enable_vectors: bool = False
    vector_model: str = "Xenova/bge-small-en-v1.5"
    enable_reranker: bool = True
    reranker_model: str = "Alibaba-NLP/gte-reranker-modernbert-base"
    prewarm_vectors: bool = True
    sync_interval_seconds: int = 0
    workspace_root: Path | None = None
    allowed_origins: tuple[str, ...] = ("http://127.0.0.1:8790", "http://localhost:8790")

    @property
    def db_path(self) -> Path:
        return self.home / "memory.db"

    @property
    def lock_path(self) -> Path:
        return self.home / "memd.lock"

    @property
    def run_info_path(self) -> Path:
        return self.home / "memd.run.json"

    @property
    def admin_token_path(self) -> Path:
        return self.secrets_dir / "memd-admin.token"

    @property
    def redact_key_path(self) -> Path:
        return self.secrets_dir / "memd-redact.key"

    def client_token_path(self, client_id: str) -> Path:
        return self.tokens_dir / f"{client_id}.token"

    def ensure_dirs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.tokens_dir.mkdir(parents=True, exist_ok=True)
        self.secrets_dir.mkdir(parents=True, exist_ok=True)


def load_config(
    *,
    home: str | Path | None = None,
    port: int | None = None,
    tokens_dir: str | Path | None = None,
    secrets_dir: str | Path | None = None,
    enable_vectors: bool | None = None,
    enable_reranker: bool | None = None,
    reranker_model: str | None = None,
    prewarm_vectors: bool | None = None,
    sync_interval_seconds: int | None = None,
    workspace_root: str | Path | None = None,
) -> MemdConfig:
    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".local" / "share"))
    user_home = Path.home()

    resolved_home = Path(home or os.environ.get("MEMD_HOME") or (local_app / "memd" / "default"))
    resolved_tokens = Path(
        tokens_dir
        or os.environ.get("MEMD_TOKENS_DIR")
        or (user_home / ".tokens" / "memd")
    )
    resolved_secrets = Path(
        secrets_dir
        or os.environ.get("MEMD_SECRETS_DIR")
        or (user_home / ".secrets" / "memd")
    )
    env_port = os.environ.get("MEMD_PORT")
    resolved_port = port if port is not None else (int(env_port) if env_port is not None else 8795)
    env_vec = os.environ.get("MEMD_VECTORS", "0").strip().lower() in {"1", "true", "yes"}
    resolved_vec = enable_vectors if enable_vectors is not None else env_vec
    env_rr = os.environ.get("MEMD_RERANKER", "1").strip().lower() in {"1", "true", "yes"}
    resolved_rr = enable_reranker if enable_reranker is not None else env_rr
    resolved_rr_model = (
        reranker_model
        or os.environ.get("MEMD_RERANKER_MODEL")
        or "Alibaba-NLP/gte-reranker-modernbert-base"
    )
    env_prewarm = os.environ.get("MEMD_PREWARM_VECTORS", "1").strip().lower() in {"1", "true", "yes"}
    resolved_prewarm = prewarm_vectors if prewarm_vectors is not None else env_prewarm
    env_sync = os.environ.get("MEMD_SYNC_INTERVAL", "0").strip()
    resolved_sync = (
        int(sync_interval_seconds)
        if sync_interval_seconds is not None
        else (int(env_sync) if env_sync.isdigit() else 0)
    )
    raw_ws = workspace_root or os.environ.get("MEMD_WORKSPACE_ROOT")
    resolved_ws = Path(raw_ws) if raw_ws else None

    return MemdConfig(
        home=resolved_home,
        tokens_dir=resolved_tokens,
        secrets_dir=resolved_secrets,
        port=resolved_port,
        enable_vectors=resolved_vec,
        enable_reranker=resolved_rr,
        reranker_model=resolved_rr_model,
        prewarm_vectors=resolved_prewarm,
        sync_interval_seconds=max(0, resolved_sync),
        workspace_root=resolved_ws,
    )
