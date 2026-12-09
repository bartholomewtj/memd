"""Hardened read-only SQL sandbox for mem_sql (H3: view-source authorizer, cached_statements=0, 1.5 s abort, public_repo isolation)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any

from memd.auth import AuthPrincipal, is_tainted, latch_taint
from memd.db import Database
from memd.state import MemdError, resolve_scope_name

TRUSTED_VIEWS = frozenset({"v_scopes", "v_facts", "v_fact_history", "v_events_trusted"})
ALL_VIEWS = TRUSTED_VIEWS | frozenset({"v_events_all"})
UNDERLYING_TABLES = frozenset({"scopes", "facts", "fact_history", "events", "event_supersessions"})

SAFE_FUNCTIONS = frozenset(
    {
        "abs",
        "avg",
        "cast",
        "coalesce",
        "count",
        "date",
        "datetime",
        "glob",
        "group_concat",
        "hex",
        "ifnull",
        "iif",
        "instr",
        "json",
        "json_array",
        "json_array_length",
        "json_extract",
        "json_group_array",
        "json_group_object",
        "json_object",
        "json_type",
        "json_valid",
        "julianday",
        "length",
        "like",
        "lower",
        "ltrim",
        "max",
        "min",
        "nullif",
        "printf",
        "replace",
        "round",
        "rtrim",
        "sign",
        "strftime",
        "substr",
        "substring",
        "sum",
        "time",
        "total",
        "trim",
        "typeof",
        "unicode",
        "unixepoch",
        "upper",
    }
)

DEFAULT_SQL_ROWS = 25
MAX_SQL_ROWS = 200
MAX_SQL_PAYLOAD_BYTES = 10240
MAX_SQL_SINGLE_ROW_BYTES = 32768
MAX_SQL_BODY_PREVIEW_CHARS = 500
SQL_TIMEOUT_SECONDS = 1.5
PROGRESS_STEP_OPS = 10000


class SqlSandbox:
    """Two dedicated mode=ro, cached_statements=0 connections with view-source authorization + public_repo TEMP VIEW isolation."""

    def __init__(self, db: Database, *, timeout_seconds: float = SQL_TIMEOUT_SECONDS) -> None:
        self.db = db
        self.timeout_seconds = timeout_seconds
        self._lock_trusted = threading.Lock()
        self._lock_all = threading.Lock()
        self._conn_trusted: sqlite3.Connection | None = None
        self._conn_all: sqlite3.Connection | None = None

    def _open_sandbox_conn(self) -> sqlite3.Connection:
        conn = self.db.open_ro(cached_statements=0)
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        return conn

    def _open_public_scoped_conn(self, scope: str) -> sqlite3.Connection:
        """Create an isolated RO connection whose TEMP views shadow main v_* restricted strictly to `scope`."""
        uri = f"file:{self.db.config.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False, cached_statements=0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        escaped = scope.replace("'", "''")
        conn.execute(f"CREATE TEMP VIEW v_scopes AS SELECT * FROM main.v_scopes WHERE scope = '{escaped}'")
        conn.execute(f"CREATE TEMP VIEW v_facts AS SELECT * FROM main.v_facts WHERE scope = '{escaped}'")
        conn.execute(f"CREATE TEMP VIEW v_fact_history AS SELECT * FROM main.v_fact_history WHERE scope = '{escaped}'")
        conn.execute(f"CREATE TEMP VIEW v_events_trusted AS SELECT * FROM main.v_events_trusted WHERE scope = '{escaped}'")
        conn.execute(f"CREATE TEMP VIEW v_events_all AS SELECT * FROM main.v_events_all WHERE scope = '{escaped}'")
        conn.execute("PRAGMA query_only = ON")
        return conn

    def _get_conn(self, include_untrusted: bool) -> tuple[sqlite3.Connection, threading.Lock]:
        if include_untrusted:
            if self._conn_all is None:
                self._conn_all = self._open_sandbox_conn()
            return self._conn_all, self._lock_all
        if self._conn_trusted is None:
            self._conn_trusted = self._open_sandbox_conn()
        return self._conn_trusted, self._lock_trusted

    def _public_locked_scope(self, principal: AuthPrincipal) -> str | None:
        if not principal.default_scope:
            return None
        ro = self.db.open_ro()
        try:
            resolved = resolve_scope_name(ro, principal.default_scope)
            if not resolved:
                return None
            row = ro.execute("SELECT visibility FROM scopes WHERE scope = ?", (resolved,)).fetchone()
            if row is not None and str(row["visibility"]) == "public_repo":
                return resolved
            return None
        finally:
            ro.close()

    def close(self) -> None:
        with self._lock_trusted:
            if self._conn_trusted is not None:
                self._conn_trusted.close()
                self._conn_trusted = None
        with self._lock_all:
            if self._conn_all is not None:
                self._conn_all.close()
                self._conn_all = None

    def execute(
        self,
        principal: AuthPrincipal,
        sql: str,
        *,
        params: list[Any] | None = None,
        include_untrusted: bool = False,
        max_rows: int = DEFAULT_SQL_ROWS,
    ) -> dict[str, Any]:
        if not isinstance(sql, str) or not sql.strip():
            raise MemdError("INVALID_SQL", "sql must be a non-empty SELECT statement")
        if max_rows < 1 or max_rows > MAX_SQL_ROWS:
            raise MemdError("INVALID_MAX_ROWS", f"max_rows must be between 1 and {MAX_SQL_ROWS}")

        allowed_views = ALL_VIEWS if include_untrusted else TRUSTED_VIEWS
        pub_scope = self._public_locked_scope(principal)
        state = {"touched_untrusted": False}

        def authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None) -> int:
            if action in (sqlite3.SQLITE_SELECT, getattr(sqlite3, "SQLITE_RECURSIVE", 33)):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION:
                fn = (arg2 or "").lower()
                return sqlite3.SQLITE_OK if fn in SAFE_FUNCTIONS else sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ:
                if arg1 == "v_events_all" or source == "v_events_all":
                    state["touched_untrusted"] = True

                if pub_scope is not None:
                    # Public-repo clients may ONLY address TEMP shadow views directly (main.* is DENIED!)
                    if source is None:
                        if db_name == "temp" and arg1 in allowed_views:
                            return sqlite3.SQLITE_OK
                        if db_name in ("main", None, "") and arg1 == "event_supersessions" and arg2 == "":
                            return sqlite3.SQLITE_OK
                        return sqlite3.SQLITE_DENY
                    if source in allowed_views and db_name == "main" and (arg1 in allowed_views or arg1 in UNDERLYING_TABLES):
                        return sqlite3.SQLITE_OK
                    return sqlite3.SQLITE_DENY

                if db_name not in ("main", None, ""):
                    return sqlite3.SQLITE_DENY
                if source is None:
                    if arg1 in allowed_views:
                        return sqlite3.SQLITE_OK
                    # SQLite 3.50+ outer-join empty-column probe on event_supersessions via v_events_*
                    # NEVER allow raw `events` (keeps SELECT count(*) FROM events denied)
                    if arg1 == "event_supersessions" and arg2 == "":
                        return sqlite3.SQLITE_OK
                    return sqlite3.SQLITE_DENY
                if source in allowed_views and arg1 in UNDERLYING_TABLES:
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_DENY

        t0 = time.perf_counter()

        def _run_on_conn(conn: sqlite3.Connection) -> tuple[list[str], list[Any]]:
            deadline = time.monotonic() + self.timeout_seconds

            def progress_cb() -> int:
                return 1 if time.monotonic() >= deadline else 0

            conn.set_authorizer(authorizer)
            conn.set_progress_handler(progress_cb, PROGRESS_STEP_OPS)
            try:
                cur = conn.execute(sql, list(params or []))
                cols = [d[0] for d in (cur.description or [])]
                rows = cur.fetchmany(max_rows + 1)
                return cols, rows
            except sqlite3.DatabaseError as exc:
                msg = str(exc)
                if "interrupted" in msg.lower():
                    raise MemdError("SQL_TIMEOUT", f"Query exceeded {self.timeout_seconds:.1f}s timeout") from exc
                if "not authorized" in msg.lower() or "prohibited" in msg.lower():
                    raise MemdError("SQL_UNAUTHORIZED", f"Query blocked by sandbox authorizer: {msg}") from exc
                raise MemdError("SQL_ERROR", msg) from exc
            finally:
                conn.set_progress_handler(None, 0)
                conn.set_authorizer(None)

        if pub_scope is not None:
            pconn = self._open_public_scoped_conn(pub_scope)
            try:
                columns, raw_rows = _run_on_conn(pconn)
            finally:
                pconn.close()
        else:
            conn, lock = self._get_conn(include_untrusted)
            with lock:
                columns, raw_rows = _run_on_conn(conn)

        # Unconditional access-based taint latch BEFORE returning any rows (defeats group_concat bypass, H3)
        if state["touched_untrusted"]:
            latch_taint(self.db, principal, external_seq=0)

        truncated = len(raw_rows) > max_rows
        rows_out: list[list[Any]] = []
        body_col_idxs = {i for i, col in enumerate(columns) if str(col).lower() == "body"}
        byte_budget = MAX_SQL_PAYLOAD_BYTES
        used_bytes = len(json.dumps(columns).encode("utf-8")) + 128

        for raw in raw_rows[:max_rows]:
            row_list: list[Any] = []
            for idx, v in enumerate(tuple(raw)):
                if isinstance(v, (bytes, bytearray)):
                    row_list.append(v.hex())
                elif idx in body_col_idxs and isinstance(v, str) and len(v) > MAX_SQL_BODY_PREVIEW_CHARS:
                    if v.startswith("«external»") and v.endswith("«/external»"):
                        inner = v[len("«external»") : -len("«/external»")]
                        if len(inner) > MAX_SQL_BODY_PREVIEW_CHARS:
                            inner = inner[:MAX_SQL_BODY_PREVIEW_CHARS].rstrip() + "… [truncated; use mem_read or substr()]"
                        row_list.append(f"«external»{inner}«/external»")
                    else:
                        row_list.append(
                            v[:MAX_SQL_BODY_PREVIEW_CHARS].rstrip() + "… [truncated; use mem_read or substr()]"
                        )
                else:
                    row_list.append(v)
            row_size = len(json.dumps(row_list, ensure_ascii=False).encode("utf-8")) + 2
            if rows_out:
                if used_bytes + row_size > byte_budget:
                    truncated = True
                    break
            elif used_bytes + row_size > MAX_SQL_SINGLE_ROW_BYTES:
                truncated = True
                break
            used_bytes += row_size
            rows_out.append(row_list)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "columns": columns,
            "rows": rows_out,
            "truncated": truncated,
            "tainted_session": is_tainted(self.db, principal),
            "latency_ms": latency_ms,
        }
