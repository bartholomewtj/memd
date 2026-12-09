"""SQLite WAL connection manager, lifetime OS lockfile, and safe backup/checkpoint helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from memd.config import MemdConfig
from memd.sanitize import ensure_redact_key

SCHEMA_SQL_PATH = Path(__file__).with_name("schema.sql")

PRAGMAS_SQL = """
PRAGMA journal_mode       = WAL;
PRAGMA synchronous        = NORMAL;
PRAGMA foreign_keys       = ON;
PRAGMA recursive_triggers = ON;
PRAGMA secure_delete      = ON;
PRAGMA busy_timeout       = 5000;
"""

DEFAULT_SCOPES: list[tuple[str, str, str, str | None, str]] = [
    ("personal", "Personal notes, preferences, career", "private", None, "[]"),
    ("global", "Cross-project workspace rules", "private", None, "[]"),
]

SYSTEM_CLIENTS: list[tuple[str, str, int, int]] = [
    ("cli-admin", "system_admin", 1, 1),
    ("ingest-claude", "agent", 1, 0),
    ("ingest-codex", "agent", 1, 0),
    ("ingest-t3", "agent", 1, 0),
    ("sync-files", "agent", 1, 0),
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class ProcessLock:
    """Cross-platform exclusive file lock held for daemon or offline CLI lifetime."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                if fh.tell() == 0 and self.path.stat().st_size == 0:
                    fh.write(b"0")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fh = fh
            return True
        except OSError:
            fh.close()
            return False

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._fh.close()
            self._fh = None


def apply_pragmas(conn: sqlite3.Connection) -> None:
    conn.executescript(PRAGMAS_SQL)


def init_db(config: MemdConfig, *, extra_scopes: list[tuple[str, str, str, str | None, str]] | None = None) -> Path:
    """Create and seed SQLite WAL database, redact key, and admin token."""
    config.ensure_dirs()
    ensure_redact_key(config.redact_key_path)
    if not config.admin_token_path.exists():
        config.admin_token_path.write_text(secrets.token_urlsafe(32), encoding="utf-8")

    conn = sqlite3.connect(config.db_path)
    try:
        apply_pragmas(conn)
        ddl = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
        conn.executescript(ddl)
        # Enable FTS5 secure-delete on both virtual tables (M2)
        conn.execute("INSERT INTO events_fts(events_fts, rank) VALUES ('secure-delete', 1)")
        conn.execute("INSERT INTO events_tri(events_tri, rank) VALUES ('secure-delete', 1)")

        now = utc_now_iso()
        conn.execute("INSERT OR IGNORE INTO meta(k, v) VALUES ('schema_version', '1')")
        conn.execute("INSERT OR IGNORE INTO meta(k, v) VALUES ('purge_mode', '0')")
        conn.execute("INSERT OR IGNORE INTO meta(k, v) VALUES ('last_backup_ts', '')")

        for cid, ceiling, can_w, can_a in SYSTEM_CLIENTS:
            conn.execute(
                """
                INSERT OR IGNORE INTO clients(id, token_hash, trust_ceiling, default_scope, can_write, can_assert, created_at)
                VALUES (?, NULL, ?, NULL, ?, ?, ?)
                """,
                (cid, ceiling, can_w, can_a, now),
            )

        scopes_to_seed = list(DEFAULT_SCOPES) + (extra_scopes or [])
        for scope, desc, vis, repo_root, aliases_json in scopes_to_seed:
            conn.execute(
                """
                INSERT OR IGNORE INTO scopes(scope, description, visibility, repo_root, aliases_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (scope, desc, vis, repo_root, aliases_json, now),
            )
        conn.commit()
    finally:
        conn.close()
    return config.db_path


class Database:
    """Single-writer + multi-reader SQLite manager with serialized transactions."""

    def __init__(self, config: MemdConfig) -> None:
        self.config = config
        self._write_lock = threading.RLock()
        self._rw: sqlite3.Connection | None = None
        self._write_epoch: int = 0
        self.redact_key = ensure_redact_key(config.redact_key_path)

    @property
    def write_epoch(self) -> int:
        return self._write_epoch

    def open(self) -> None:
        if not self.config.db_path.exists():
            init_db(self.config)
        conn = sqlite3.connect(self.config.db_path, check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        apply_pragmas(conn)
        self._rw = conn

    def close(self) -> None:
        with self._write_lock:
            if self._rw is not None:
                try:
                    self._rw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.DatabaseError:
                    pass
                self._rw.close()
                self._rw = None

    @property
    def rw(self) -> sqlite3.Connection:
        if self._rw is None:
            raise RuntimeError("Database not opened")
        return self._rw

    @contextlib.contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self.rw
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
                self._write_epoch += 1
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.DatabaseError:
                    pass
                raise

    def open_ro(self, *, cached_statements: int = 0) -> sqlite3.Connection:
        uri = f"file:{self.config.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False, cached_statements=cached_statements)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA query_only = ON")
        return conn

    def checkpoint_truncate(self) -> None:
        with self._write_lock:
            self.rw.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def backup(self, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        with self._write_lock:
            escaped = str(dest).replace("'", "''")
            self.rw.execute(f"VACUUM INTO '{escaped}'")
            self.rw.execute(
                "INSERT INTO meta(k, v) VALUES ('last_backup_ts', ?) "
                "ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                (utc_now_iso(),),
            )
        return dest


def register_client(
    db: Database,
    client_id: str,
    *,
    trust_ceiling: str = "agent",
    default_scope: str | None = "personal",
    can_write: bool = True,
    can_assert: bool = True,
) -> tuple[str, Path]:
    """Create a bearer-authenticated MCP client (strictly capped at external or agent — NEVER user)."""
    if trust_ceiling not in {"external", "agent"}:
        raise ValueError("MCP bearer clients may only have trust_ceiling 'external' or 'agent'")
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).digest()
    now = utc_now_iso()
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO clients(id, token_hash, trust_ceiling, default_scope, can_write, can_assert, revoked_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
            ON CONFLICT(id) DO UPDATE SET
                token_hash = excluded.token_hash,
                trust_ceiling = excluded.trust_ceiling,
                default_scope = excluded.default_scope,
                can_write = excluded.can_write,
                can_assert = excluded.can_assert,
                revoked_at = NULL
            """,
            (client_id, token_hash, trust_ceiling, default_scope, int(can_write), int(can_assert), now),
        )
    db.config.ensure_dirs()
    tok_path = db.config.client_token_path(client_id)
    tok_path.write_text(token, encoding="utf-8")
    return token, tok_path


def write_run_info(config: MemdConfig, *, port: int, instance_id: str, status: str) -> None:
    payload = {"pid": os.getpid(), "port": port, "instance_id": instance_id, "status": status}
    tmp = config.run_info_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(config.run_info_path)
