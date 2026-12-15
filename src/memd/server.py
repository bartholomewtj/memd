"""Streamable HTTP MCP server (6 tools + 2 resources), /health, /admin/* RPC, and Host/Origin/Bearer middleware."""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import secrets
import socket
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route

from memd.auth import (
    AuthPrincipal,
    authenticate_admin_token,
    authenticate_mcp_bearer,
    issue_nonce,
    redeem_nonce,
)
from memd.config import MemdConfig
from memd.context import list_facts_and_proposals, render_brief
from memd.db import Database, ProcessLock, init_db, utc_now_iso, write_run_info
from memd.ingest.claude_code import ingest_claude_dir
from memd.ingest.codex import ingest_codex_dir
from memd.ingest.t3 import ingest_t3_dir
from memd.reranker import OnnxCrossEncoderReranker, Reranker
from memd.search import read_event_window, search_memory
from memd.sqltool import SqlSandbox
from memd.state import (
    MemdError,
    pin_fact,
    purge_events,
    rebuild_derived,
    redact_event,
    resolve_proposal,
    write_event_and_assertions,
)
from memd.sync_files import sync_registered_scopes
from memd.vectors import OnnxBgeSmallEmbedder, VectorIndex

_CURRENT_PRINCIPAL: contextvars.ContextVar[AuthPrincipal | None] = contextvars.ContextVar(
    "memd_current_principal", default=None
)

SCHEMA_RESOURCE_TEXT = """-- memd Read-Only SQL Views (accessible via mem_sql)
-- NOTE: mem_sql queries ONLY these v_* views (FTS5 tables and raw events are not exposed; use mem_search for FTS/grep).

CREATE VIEW v_scopes AS
    SELECT scope, description, visibility, repo_root, aliases_json FROM scopes;

CREATE VIEW v_facts AS
    SELECT scope, key, value_json, asserted_seq, trust_rank, status, contender_seq, pinned, updated_ts
    FROM facts WHERE deleted_at_ts IS NULL;

CREATE VIEW v_fact_history AS
    SELECT assert_seq, scope, key, op, prev_value_json, new_value_json, trust_rank, client_id, ts
    FROM fact_history;

CREATE VIEW v_events_trusted AS
    SELECT seq, ts, scope, client_id, session_id, trust, kind, origin_role,
           subject, tags, source_uri, parent_seq, supersedes_seq, superseded_by_seq, body
    FROM events -- filtered to trust IN ('agent','user') AND redacted_at IS NULL;

CREATE VIEW v_events_all AS
    SELECT seq, ts, scope, client_id, session_id, trust, kind, origin_role,
           subject, tags, source_uri, parent_seq, supersedes_seq, superseded_by_seq, body
    FROM events -- includes external/agent_tainted (fenced); accessing latches session taint!

-- Example queries:
-- SELECT scope, key, value_json, trust_rank, status FROM v_facts WHERE scope = ?;
-- SELECT seq, ts, kind, subject, body FROM v_events_trusted WHERE scope = ? AND superseded_by_seq IS NULL ORDER BY seq DESC LIMIT 10;
-- SELECT assert_seq, op, prev_value_json, new_value_json, ts FROM v_fact_history WHERE scope = ? AND key = ? ORDER BY assert_seq ASC;
"""


def _require_principal() -> AuthPrincipal:
    p = _CURRENT_PRINCIPAL.get()
    if p is None:
        raise MemdError("UNAUTHORIZED", "Missing or invalid Bearer token")
    return p


class MemdRuntime:
    """Holds Database, SqlSandbox, optional VectorIndex, instance_id, and Starlette ASGI app."""

    def __init__(
        self,
        config: MemdConfig,
        *,
        db: Database | None = None,
        vector_index: VectorIndex | None = None,
        reranker: Reranker | None = None,
        shutdown_callback: Any | None = None,
    ) -> None:
        self.config = config
        self.instance_id = secrets.token_hex(12)
        self.started_at = time.time()
        self.bound_port: int = config.port
        self._shutdown_callback = shutdown_callback

        if db is None:
            if not config.db_path.exists():
                init_db(config)
            self.db = Database(config)
            self.db.open()
            self._owns_db = True
        else:
            self.db = db
            self._owns_db = False

        self.sandbox = SqlSandbox(self.db)

        models_dir = (
            Path(os.environ["MEMD_MODELS_DIR"])
            if os.environ.get("MEMD_MODELS_DIR")
            else (config.home / "models")
        )
        if vector_index is not None:
            self.vector_index: VectorIndex | None = vector_index
        elif config.enable_vectors:
            embedder = OnnxBgeSmallEmbedder(
                model_id=config.vector_model,
                cache_dir=models_dir,
            )
            vi = VectorIndex(self.db, embedder)
            vi.load_from_db()
            self.vector_index = vi
        else:
            self.vector_index = None

        if reranker is not None:
            self.reranker: Reranker | None = reranker
        elif config.enable_vectors and config.enable_reranker:
            self.reranker = OnnxCrossEncoderReranker(
                model_id=config.reranker_model,
                cache_dir=models_dir,
                defer_until_ready=bool(config.prewarm_vectors),
            )
        else:
            self.reranker = None

        self._stop_event = threading.Event()
        self._sync_lock = threading.Lock()
        self._sync_thread: threading.Thread | None = None
        self.last_sync_at: str | None = None
        self.last_sync_summary: dict[str, Any] | None = None

        if self.vector_index is not None and config.prewarm_vectors:
            self.vector_index.start_background_warmup()
        if self.reranker is not None and config.prewarm_vectors and hasattr(self.reranker, "start_background_warmup"):
            self.reranker.start_background_warmup()

        if config.sync_interval_seconds > 0:
            self._start_background_sync(config.sync_interval_seconds)

        self.mcp = self._build_mcp_server()
        self.app = self._build_asgi_app()

    def run_sync_tick(
        self,
        *,
        sync_files: bool = True,
        ingest_source: str | None = "all",
        index_vectors: bool = True,
        workspace_root: Path | None = None,
        max_events: int = 100,
    ) -> dict[str, Any]:
        """Run one bounded read-only Markdown sync + transcript ingest + vector index tick."""
        ws_root = workspace_root or self.config.workspace_root
        with self._sync_lock:
            out: dict[str, Any] = {"ts": utc_now_iso()}
            if sync_files:
                extra = [("global", ws_root, False)] if (ws_root and ws_root.exists()) else []
                sres = sync_registered_scopes(self.db, extra_roots=extra)
                out["sync_files"] = sres.get("counts", {})
            if ingest_source:
                ing: dict[str, Any] = {}
                if ingest_source in ("all", "claude"):
                    ing["claude"] = ingest_claude_dir(self.db, workspace_root=ws_root, max_events=max_events)
                if ingest_source in ("all", "codex"):
                    ing["codex"] = ingest_codex_dir(self.db, workspace_root=ws_root, max_events=max_events)
                if ingest_source in ("all", "t3"):
                    ing["t3"] = ingest_t3_dir(self.db, workspace_root=ws_root, max_events=max_events)
                out["ingest"] = ing
            if index_vectors and self.vector_index is not None:
                newly = self.vector_index.index_missing(kinds=("note", "decision", "episode", "doc"))
                out["vectors_newly_indexed"] = newly
                out["total_vectors"] = len(self.vector_index._seqs)
            self.last_sync_at = out["ts"]
            self.last_sync_summary = out
            return out

    def _start_background_sync(self, interval_seconds: int) -> None:
        def _loop() -> None:
            # Brief initial delay so startup and ONNX pre-warm stay snappy
            if self._stop_event.wait(min(10.0, float(interval_seconds))):
                return
            while not self._stop_event.is_set():
                try:
                    self.run_sync_tick(sync_files=True, ingest_source="all", index_vectors=True, max_events=100)
                except Exception:
                    pass
                if self._stop_event.wait(float(interval_seconds)):
                    return

        t = threading.Thread(target=_loop, name="memd-background-sync", daemon=True)
        self._sync_thread = t
        t.start()

    def close(self) -> None:
        self._stop_event.set()
        self.sandbox.close()
        if self._owns_db:
            self.db.close()

    def _build_mcp_server(self) -> MCPServer:
        mcp = MCPServer(
            name="memd",
            version="2.4.0",
            instructions=(
                "Local memory daemon. (1) Call mem_brief(scope) first for pinned and scope-unique verified L0 facts; "
                "(2) batch up to 4 focused sub-queries in ONE mem_search(query=[...]) call (returns L0 state, top snippets, "
                "revision lineage, and private cross_scope_related/cross_scope_state; omit scope to search all scopes); "
                "(3) act directly once L0 state or top snippets supply the needed values—skip redundant mem_read/mem_facts/"
                "mem_sql verification rounds; (4) use mem_read only when a long-doc snippet is truncated or include_history=true."
            ),
        )

        ro_ann = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
        rw_ann = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)

        @mcp.tool(
            name="mem_brief",
            description="Return <=500-token L0 verified state brief (pinned and scope-unique facts, contested items, pending proposals count) for a scope.",
            annotations=ro_ann,
        )
        async def mem_brief(scope: str | None = None, include_proposals: bool = True) -> dict[str, Any]:
            p = _require_principal()
            try:
                return await asyncio.to_thread(
                    render_brief, self.db, p, scope=scope, include_proposals=include_proposals
                )
            except MemdError as e:
                return e.to_dict()

        @mcp.tool(
            name="mem_search",
            description=(
                "Hybrid search over memory (L0 state + Porter/Trigram FTS5 + grep + revision promotion + local vectors + "
                "private cross-scope pointers). Pass query as a list of up to 4 focused sub-queries to retrieve multiple "
                "topics in a single round-trip; omit scope to search all allowed scopes."
            ),
            annotations=ro_ann,
        )
        async def mem_search(
            query: str | list[str],
            scope: str | list[str] | None = None,
            kinds: list[str] | None = None,
            since: str | None = None,
            until: str | None = None,
            mode: str = "auto",
            include_state: bool = True,
            include_superseded: bool = False,
            include_untrusted: bool = False,
            budget_tokens: int = 950,
            limit: int = 8,
            cursor: str | None = None,
        ) -> dict[str, Any]:
            p = _require_principal()
            try:
                return await asyncio.to_thread(
                    search_memory,
                    self.db,
                    p,
                    query=query,
                    scope=scope,
                    kinds=kinds,
                    since=since,
                    until=until,
                    mode=mode,
                    include_state=include_state,
                    include_superseded=include_superseded,
                    include_untrusted=include_untrusted,
                    budget_tokens=budget_tokens,
                    limit=limit,
                    cursor=cursor,
                    vector_index=self.vector_index,
                    reranker=self.reranker,
                )
            except MemdError as e:
                return e.to_dict()

        @mcp.tool(
            name="mem_read",
            description=(
                "Read full body of a mem://seq or session:<id> event (plus superseded_by_seq warning and optional "
                "revision_chain when include_history=true). Defaults to target event only for curated docs/decisions/notes "
                "and +-2 same-session turns for chat turns; set before/after explicitly if extra neighbors are needed."
            ),
            annotations=ro_ann,
        )
        async def mem_read(
            ref: str,
            before: int | None = None,
            after: int | None = None,
            include_history: bool = False,
            include_untrusted: bool = False,
            max_tokens: int = 2000,
        ) -> dict[str, Any]:
            p = _require_principal()
            try:
                return await asyncio.to_thread(
                    read_event_window,
                    self.db,
                    p,
                    ref=ref,
                    before=before,
                    after=after,
                    include_history=include_history,
                    include_untrusted=include_untrusted,
                    max_tokens=max_tokens,
                )
            except MemdError as e:
                return e.to_dict()

        @mcp.tool(
            name="mem_sql",
            description=(
                "Execute read-only SQL over v_scopes, v_facts, v_fact_history, v_events_trusted "
                "(and v_events_all when include_untrusted=true). Defaults to max_rows=25 (10 KiB payload cap); "
                "raw `body` columns preview up to 500 chars—use mem_read or substr() for full bodies."
            ),
            annotations=ro_ann,
        )
        async def mem_sql(
            sql: str,
            params: list[Any] | None = None,
            include_untrusted: bool = False,
            max_rows: int = 25,
        ) -> dict[str, Any]:
            p = _require_principal()
            try:
                return await asyncio.to_thread(
                    self.sandbox.execute,
                    p,
                    sql,
                    params=params,
                    include_untrusted=include_untrusted,
                    max_rows=max_rows,
                )
            except MemdError as e:
                return e.to_dict()

        @mcp.tool(
            name="mem_write",
            description="Append an immutable memory event (note/decision/episode/doc) with optional supersession and atomic CAS L0 assertions.",
            annotations=rw_ann,
        )
        async def mem_write(
            body: str,
            scope: str | None = None,
            kind: str = "note",
            subject: str | None = None,
            tags: list[str] | None = None,
            source_uri: str | None = None,
            supersedes_seq: int | None = None,
            trust_downgrade: str | None = None,
            tainted: bool = False,
            allow_new_scope: bool = False,
            assert_facts: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            p = _require_principal()
            try:
                res = await asyncio.to_thread(
                    write_event_and_assertions,
                    self.db,
                    p,
                    body=body,
                    scope=scope,
                    kind=kind,
                    subject=subject,
                    tags=tags,
                    source_uri=source_uri,
                    supersedes_seq=supersedes_seq,
                    trust_downgrade=trust_downgrade,
                    tainted=tainted,
                    allow_new_scope=allow_new_scope,
                    assertions=assert_facts,
                )
                if self.vector_index is not None and "seq" in res and not res.get("deduplicated"):
                    try:
                        await asyncio.to_thread(self.vector_index.index_seq, int(res["seq"]))
                    except Exception:
                        pass
                return res
            except MemdError as e:
                return e.to_dict()

        @mcp.tool(
            name="mem_facts",
            description="List active/contested L0 structured facts and pending proposals for a scope.",
            annotations=ro_ann,
        )
        async def mem_facts(
            scope: str | None = None,
            prefix: str | None = None,
            include_contested: bool = True,
        ) -> dict[str, Any]:
            p = _require_principal()
            try:
                return await asyncio.to_thread(
                    list_facts_and_proposals,
                    self.db,
                    p,
                    scope=scope,
                    prefix=prefix,
                    include_contested=include_contested,
                )
            except MemdError as e:
                return e.to_dict()

        @mcp.resource(
            "memory://brief/{scope}",
            name="scope_brief",
            description="L0 structured state brief (<=500 tokens) for a scope.",
            mime_type="application/json",
        )
        async def res_brief(scope: str) -> str:
            p = _require_principal()
            data = await asyncio.to_thread(render_brief, self.db, p, scope=scope)
            return json.dumps(data, ensure_ascii=False)

        @mcp.resource(
            "memory://schema",
            name="sql_schema",
            description="Safe read-only v_* view definitions and example queries for mem_sql.",
            mime_type="text/plain",
        )
        async def res_schema() -> str:
            return SCHEMA_RESOURCE_TEXT

        return mcp

    def _allowed_hosts(self) -> set[str]:
        hosts = {"127.0.0.1", "localhost", "testserver"}
        if self.bound_port:
            hosts.add(f"127.0.0.1:{self.bound_port}")
            hosts.add(f"localhost:{self.bound_port}")
        if self.config.port:
            hosts.add(f"127.0.0.1:{self.config.port}")
            hosts.add(f"localhost:{self.config.port}")
        return hosts

    def _allowed_origins(self) -> set[str]:
        origins = set(self.config.allowed_origins)
        if self.bound_port:
            origins.add(f"http://127.0.0.1:{self.bound_port}")
            origins.add(f"http://localhost:{self.bound_port}")
        return origins

    def _build_asgi_app(self) -> Any:
        mcp_app = self.mcp.streamable_http_app(
            streamable_http_path="/",
            json_response=True,
            stateless_http=True,
            transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
            host=self.config.host,
        )

        async def health(_request: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "status": "ok",
                    "instance_id": self.instance_id,
                    "port": self.bound_port,
                    "vectors_enabled": self.vector_index is not None,
                    "vectors_ready": self.vector_index.is_ready if self.vector_index is not None else False,
                    "reranker_enabled": self.reranker is not None,
                    "reranker_ready": self.reranker.is_ready if self.reranker is not None else False,
                    "reranker_model": self.reranker.model_id if self.reranker is not None else None,
                    "sync_enabled": self.config.sync_interval_seconds > 0,
                    "sync_interval_seconds": self.config.sync_interval_seconds,
                    "last_sync_at": self.last_sync_at,
                    "uptime_s": round(time.time() - self.started_at, 2),
                }
            )

        async def _require_admin(request: Request) -> AuthPrincipal | None:
            auth = request.headers.get("authorization", "")
            tok = auth[7:].strip() if auth.lower().startswith("bearer ") else None
            return await asyncio.to_thread(authenticate_admin_token, self.db, tok)

        async def admin_dispatch(request: Request) -> JSONResponse:
            admin = await _require_admin(request)
            if admin is None:
                return JSONResponse({"error": "UNAUTHORIZED", "message": "Invalid admin token"}, status_code=401)
            action = request.path_params["action"]
            try:
                body = await request.json() if await request.body() else {}
            except Exception:
                body = {}

            try:
                if action == "nonce":
                    raw = await asyncio.to_thread(
                        issue_nonce,
                        self.db,
                        str(body["action"]),
                        str(body["target_ref"]),
                        ttl_seconds=int(body.get("ttl_seconds", 120)),
                    )
                    return JSONResponse({"nonce": raw})

                if action == "pin":
                    nonce = body.get("nonce")
                    target_ref = f"{body['scope']}/{body['key']}"
                    if nonce is not None:
                        ok = await asyncio.to_thread(redeem_nonce, self.db, str(nonce), "pin_fact", target_ref)
                        if not ok:
                            return JSONResponse({"error": "INVALID_NONCE"}, status_code=403)
                    res = await asyncio.to_thread(
                        pin_fact, self.db, str(body["scope"]), str(body["key"]), bool(body.get("pinned", True))
                    )
                    return JSONResponse(res)

                if action in ("confirm", "reject"):
                    pseq = int(body["proposal_seq"])
                    nonce = body.get("nonce")
                    n_action = "confirm_proposal" if action == "confirm" else "reject_proposal"
                    if nonce is not None:
                        ok = await asyncio.to_thread(redeem_nonce, self.db, str(nonce), n_action, str(pseq))
                        if not ok:
                            return JSONResponse({"error": "INVALID_NONCE"}, status_code=403)
                    verdict = "approved" if action == "confirm" else "rejected"
                    res = await asyncio.to_thread(
                        resolve_proposal, self.db, pseq, verdict, reason=body.get("reason")
                    )
                    return JSONResponse(res)

                if action == "write_user":
                    res = await asyncio.to_thread(
                        write_event_and_assertions,
                        self.db,
                        admin,
                        body=str(body["body"]),
                        scope=body.get("scope"),
                        kind=str(body.get("kind", "note")),
                        subject=body.get("subject"),
                        tags=body.get("tags"),
                        source_uri=body.get("source_uri"),
                        supersedes_seq=body.get("supersedes_seq"),
                        allow_new_scope=bool(body.get("allow_new_scope", False)),
                        assertions=body.get("assert_facts"),
                    )
                    return JSONResponse(res)

                if action == "redact":
                    res = await asyncio.to_thread(
                        redact_event, self.db, int(body["seq"]), str(body.get("reason", "admin redact"))
                    )
                    if self.vector_index is not None:
                        await asyncio.to_thread(self.vector_index.load_from_db)
                    return JSONResponse(res)

                if action == "purge":
                    seqs = [int(s) for s in body.get("seqs", [])]
                    res = await asyncio.to_thread(purge_events, self.db, seqs)
                    if self.vector_index is not None:
                        await asyncio.to_thread(self.vector_index.load_from_db)
                    return JSONResponse(res)

                if action == "rebuild":
                    def _do_rebuild() -> dict[str, int]:
                        with self.db.write_tx() as conn:
                            return rebuild_derived(conn)

                    res = await asyncio.to_thread(_do_rebuild)
                    return JSONResponse(res)

                if action == "sync":
                    ws_raw = body.get("workspace_root")
                    ws_path = Path(ws_raw) if ws_raw else None
                    res = await asyncio.to_thread(
                        self.run_sync_tick,
                        sync_files=bool(body.get("sync_files", True)),
                        ingest_source=body.get("ingest_source", "all"),
                        index_vectors=bool(body.get("index_vectors", True)),
                        workspace_root=ws_path,
                        max_events=int(body.get("max_events", 100)),
                    )
                    return JSONResponse(res)

                if action == "shutdown":
                    if self._shutdown_callback is not None:
                        threading.Timer(0.05, self._shutdown_callback).start()
                    return JSONResponse({"status": "shutting_down"})

                return JSONResponse({"error": "UNKNOWN_ACTION"}, status_code=404)
            except MemdError as e:
                return JSONResponse(e.to_dict(), status_code=400)
            except KeyError as e:
                return JSONResponse({"error": "MISSING_FIELD", "message": str(e)}, status_code=400)

        starlette_app = Starlette(
            routes=[
                Route("/health", health, methods=["GET"]),
                Route("/admin/{action}", admin_dispatch, methods=["POST"]),
                Mount("/mcp", app=mcp_app),
            ],
            lifespan=mcp_app.router.lifespan_context,
        )

        runtime = self

        class SecurityAndAuthMiddleware:
            def __init__(self, app: Any) -> None:
                self.app = app

            async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
                if scope["type"] != "http":
                    await self.app(scope, receive, send)
                    return

                headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
                path = scope.get("path", "")
                method = scope.get("method", "GET").upper()

                # 1. Exact Host header allowlist (DNS rebinding guard)
                host = headers.get("host", "").strip().lower()
                if host and host not in runtime._allowed_hosts():
                    resp = JSONResponse({"error": "FORBIDDEN_HOST", "host": host}, status_code=403)
                    await resp(scope, receive, send)
                    return

                # 2. Exact Origin allowlist + CORS preflight
                origin = headers.get("origin")
                allowed_origins = runtime._allowed_origins()
                if origin is not None:
                    if origin not in allowed_origins:
                        resp = JSONResponse({"error": "FORBIDDEN_ORIGIN", "origin": origin}, status_code=403)
                        await resp(scope, receive, send)
                        return
                    if method == "OPTIONS":
                        resp = Response(
                            status_code=204,
                            headers={
                                "Access-Control-Allow-Origin": origin,
                                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                                "Access-Control-Allow-Headers": "Authorization, Content-Type, Accept, X-Memd-Conversation-Id",
                                "Vary": "Origin",
                            },
                        )
                        await resp(scope, receive, send)
                        return

                # Wrap send to attach CORS header when Origin was validated
                async def send_with_cors(message: dict[str, Any]) -> None:
                    if origin is not None and message["type"] == "http.response.start":
                        hdrs = list(message.get("headers", []))
                        hdrs.append((b"access-control-allow-origin", origin.encode("latin1")))
                        hdrs.append((b"vary", b"Origin"))
                        message = {**message, "headers": hdrs}
                    await send(message)

                # 3. MCP Bearer authentication on /mcp
                if path == "/mcp" or path.startswith("/mcp/"):
                    auth = headers.get("authorization", "")
                    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else None
                    conv_id = headers.get("x-memd-conversation-id")
                    principal = await asyncio.to_thread(
                        authenticate_mcp_bearer, runtime.db, bearer, conv_id
                    )
                    if principal is None:
                        resp = JSONResponse(
                            {"error": "UNAUTHORIZED", "message": "Invalid or missing MCP Bearer token"},
                            status_code=401,
                        )
                        await resp(scope, receive, send_with_cors)
                        return
                    # Normalize path '/mcp' -> '/mcp/' cleanly so Starlette Mount doesn't 307 redirect POSTs
                    if path == "/mcp":
                        scope = {**scope, "path": "/mcp/"}
                    token = _CURRENT_PRINCIPAL.set(principal)
                    try:
                        await self.app(scope, receive, send_with_cors)
                    finally:
                        _CURRENT_PRINCIPAL.reset(token)
                    return

                await self.app(scope, receive, send_with_cors)

        return SecurityAndAuthMiddleware(starlette_app)


def run_daemon(config: MemdConfig) -> None:
    """Acquire lifetime ProcessLock -> bind socket (supports port 0) -> open DB -> serve until shutdown."""
    config.ensure_dirs()
    lock = ProcessLock(config.lock_path)
    if not lock.acquire():
        raise RuntimeError(f"Another memd daemon or offline CLI holds {config.lock_path}")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((config.host, config.port))
        sock.listen(128)
        actual_port = int(sock.getsockname()[1])
    except Exception:
        sock.close()
        lock.release()
        raise

    server_holder: dict[str, uvicorn.Server] = {}

    def _trigger_shutdown() -> None:
        srv = server_holder.get("server")
        if srv is not None:
            srv.should_exit = True

    runtime = MemdRuntime(config, shutdown_callback=_trigger_shutdown)
    runtime.bound_port = actual_port
    write_run_info(config, port=actual_port, instance_id=runtime.instance_id, status="ready")

    uvi_config = uvicorn.Config(
        app=runtime.app,
        host=config.host,
        port=actual_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(uvi_config)
    server_holder["server"] = server
    try:
        server.run(sockets=[sock])
    finally:
        write_run_info(config, port=actual_port, instance_id=runtime.instance_id, status="stopped")
        runtime.close()
        try:
            sock.close()
        except OSError:
            pass
        lock.release()
