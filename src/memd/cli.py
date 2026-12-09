"""Owner CLI for memd: routes admin mutations through /admin/* when daemon is live, with offline ProcessLock fallback."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from memd.auth import AuthPrincipal
from memd.config import MemdConfig, load_config
from memd.context import list_facts_and_proposals, render_brief, resolve_cwd_scope
from memd.db import Database, ProcessLock, init_db, register_client
from memd.ingest.claude_code import ingest_claude_dir
from memd.ingest.codex import ingest_codex_dir
from memd.ingest.t3 import ingest_t3_dir
from memd.mcp_stdio_shim import _load_run_info, _verify_health
from memd.server import run_daemon
from memd.state import (
    MemdError,
    pin_fact,
    purge_events,
    rebuild_derived,
    redact_event,
    resolve_proposal,
)
from memd.sync_files import sync_registered_scopes
from memd.vectors import OnnxBgeSmallEmbedder, VectorIndex


def _try_admin_http(config: MemdConfig, action: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """If a live daemon owns this MEMD_HOME, execute action via /admin/* over localhost HTTP."""
    info = _load_run_info(config.home)
    if not info or info.get("status") != "ready":
        return None
    port = int(info["port"])
    iid = str(info["instance_id"])
    if not _verify_health(port, iid, timeout=1.0):
        return None
    if not config.admin_token_path.exists():
        raise RuntimeError(f"Missing admin token at {config.admin_token_path}")
    token = config.admin_token_path.read_text(encoding="utf-8").strip()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/admin/{action}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    timeout_s = 120.0 if action == "sync" else 15.0
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Admin RPC /{action} failed (HTTP {exc.code}): {detail}") from exc


def _run_offline_locked(config: MemdConfig, fn: Any) -> Any:
    lock = ProcessLock(config.lock_path)
    if not lock.acquire():
        raise RuntimeError(f"Cannot acquire offline lock {config.lock_path} (is daemon running?)")
    db = Database(config)
    db.open()
    try:
        return fn(db)
    finally:
        db.close()
        lock.release()


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mem", description="memd local memory daemon & owner CLI")
    parser.add_argument("--home", default=None, help="Override MEMD_HOME")
    parser.add_argument("--tokens-dir", default=None, help="Override MEMD_TOKENS_DIR")
    parser.add_argument("--secrets-dir", default=None, help="Override MEMD_SECRETS_DIR")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize isolated memd database and keys")
    p_init.add_argument("--scopes-json", default=None, help="Optional JSON file of extra scopes")

    p_daemon = sub.add_parser("daemon", help="Run memd Streamable HTTP daemon")
    p_daemon.add_argument("--port", type=int, default=None, help="Bind port (0 for ephemeral)")
    p_daemon.add_argument("--vectors", action="store_true", default=False, help="Enable local ONNX int8 vector search")
    p_daemon.add_argument("--no-prewarm", action="store_true", default=False, help="Skip background ONNX pre-warming")
    p_daemon.add_argument("--sync-interval", type=int, default=None, help="Background sync/ingest interval in seconds (0=off)")
    p_daemon.add_argument("--workspace-root", default=None, help="Workspace root synced into 'global' during background ticks")

    p_client = sub.add_parser("client", help="Register an MCP bearer client (capped at agent/external)")
    p_client.add_argument("client_id")
    p_client.add_argument("--trust-ceiling", choices=["agent", "external"], default="agent")
    p_client.add_argument("--default-scope", default="personal")
    p_client.add_argument("--read-only", action="store_true", default=False)
    p_client.add_argument("--no-assert", action="store_true", default=False)

    p_brief = sub.add_parser("brief", help="Render <=500-token L0 brief (for hooks or inspection)")
    p_brief.add_argument("--cwd", default=None)
    p_brief.add_argument("--scope", default=None)

    p_props = sub.add_parser("proposals", help="List pending fact proposals")
    p_props.add_argument("--scope", default=None)

    p_pin = sub.add_parser("pin", help="Pin or unpin an active fact (rank 3)")
    p_pin.add_argument("scope")
    p_pin.add_argument("key")
    p_pin.add_argument("--unpin", action="store_true", default=False)

    p_confirm = sub.add_parser("confirm", help="Approve a pending fact proposal (rank 3)")
    p_confirm.add_argument("proposal_seq", type=int)
    p_confirm.add_argument("--reason", default=None)

    p_reject = sub.add_parser("reject", help="Reject a pending fact proposal (rank 3)")
    p_reject.add_argument("proposal_seq", type=int)
    p_reject.add_argument("--reason", default=None)

    p_redact = sub.add_parser("redact", help="Securely redact an event + rebuild derived tables")
    p_redact.add_argument("seq", type=int)
    p_redact.add_argument("--reason", required=True)

    p_purge = sub.add_parser("purge", help="Hard purge event(s) with FK closure and tombstone hash")
    p_purge.add_argument("seqs", type=int, nargs="+")

    sub.add_parser("rebuild", help="Deterministically rebuild all derived tables from events")

    p_backup = sub.add_parser("backup", help="Create atomic VACUUM INTO backup")
    p_backup.add_argument("dest")

    sub.add_parser("index-vectors", help="Build local ONNX int8 vectors for missing events")

    p_sync = sub.add_parser("sync-files", help="Read-only sync of CONTEXT/STATE/DECISIONS.md across registered scopes")
    p_sync.add_argument("--workspace-root", default=None, help="Optional root folder (e.g. C:\\workspace) synced into 'global'")

    p_ing = sub.add_parser("ingest", help="Run one bounded passive transcript ingestion tick (200 events max/source)")
    p_ing.add_argument("--source", choices=["all", "claude", "codex", "t3"], default="all")
    p_ing.add_argument("--workspace-root", default=None, help="Optional workspace root folder mapped to 'global'")
    p_ing.add_argument("--max-events", type=int, default=200)

    p_syncall = sub.add_parser("sync-all", help="Run sync-files + passive transcript ingest + vector index tick")
    p_syncall.add_argument("--workspace-root", default=None, help="Optional workspace root folder mapped to 'global'")
    p_syncall.add_argument("--max-events", type=int, default=100)

    sub.add_parser("shutdown", help="Gracefully shut down running memd daemon")

    p_audit = sub.add_parser("audit", help="Read-only workspace memory audit grounded in Worlds 1-5")
    p_audit.add_argument("path", nargs="?", default=".", help="Workspace or repo path to audit (default: .)")
    p_audit.add_argument("--list-candidates", action="store_true", help="List folder candidates for confirming scope")
    p_audit.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    p_audit.add_argument("--html-out", default="", help="Optional path to write a standalone HTML scorecard")
    p_audit.add_argument("--models", default="", help="Comma-separated primary models (e.g. claude-opus,gemini-neon)")
    p_audit.add_argument("--effort", choices=["medium", "high"], default="medium", help="Typical reasoning effort")
    p_audit.add_argument("--include-ancestors", action="store_true", help="Also inspect parent/global instruction files")
    p_audit.add_argument("--max-depth", type=int, default=4, help="Maximum directory walk depth (default: 4)")
    p_audit.add_argument("--strict-exit", action="store_true", help="Exit 2 on CRITICAL, 1 on WARN, 0 on PASS")

    args = parser.parse_args(argv)
    if args.cmd == "audit":
        from memd.audit import main as audit_main

        audit_argv: list[str] = [args.path, "--effort", args.effort, "--max-depth", str(args.max_depth)]
        if args.list_candidates:
            audit_argv.append("--list-candidates")
        if args.as_json:
            audit_argv.append("--json")
        if args.html_out:
            audit_argv.extend(["--html-out", args.html_out])
        if args.models:
            audit_argv.extend(["--models", args.models])
        if args.include_ancestors:
            audit_argv.append("--include-ancestors")
        if args.strict_exit:
            audit_argv.append("--strict-exit")
        return audit_main(audit_argv)

    config = load_config(
        home=args.home,
        port=getattr(args, "port", None),
        tokens_dir=args.tokens_dir,
        secrets_dir=args.secrets_dir,
        enable_vectors=True if getattr(args, "vectors", False) else None,
        prewarm_vectors=False if getattr(args, "no_prewarm", False) else None,
        sync_interval_seconds=getattr(args, "sync_interval", None),
        workspace_root=getattr(args, "workspace_root", None),
    )

    try:
        if args.cmd == "init":
            extra = None
            if args.scopes_json:
                raw = json.loads(Path(args.scopes_json).read_text(encoding="utf-8"))
                extra = [
                    (
                        s["scope"],
                        s.get("description", s["scope"]),
                        s["visibility"],
                        s.get("repo_root"),
                        json.dumps(s.get("aliases", [])),
                    )
                    for s in raw
                ]
            db_path = init_db(config, extra_scopes=extra)
            _print_json({"status": "initialized", "db_path": str(db_path)})
            return 0

        if args.cmd == "daemon":
            run_daemon(config)
            return 0

        if args.cmd == "client":
            def _do_client(db: Database) -> dict[str, Any]:
                _, tok_path = register_client(
                    db,
                    args.client_id,
                    trust_ceiling=args.trust_ceiling,
                    default_scope=args.default_scope,
                    can_write=not args.read_only,
                    can_assert=not (args.read_only or args.no_assert),
                )
                return {
                    "client_id": args.client_id,
                    "trust_ceiling": args.trust_ceiling,
                    "default_scope": args.default_scope,
                    "token_path": str(tok_path),
                }

            res = _run_offline_locked(config, _do_client)
            _print_json(res)
            return 0

        if args.cmd == "brief":
            db = Database(config)
            db.open()
            try:
                scope_name = args.scope
                if scope_name is None and args.cwd:
                    scope_name = resolve_cwd_scope(db, args.cwd)
                    if scope_name is None:
                        # Fail closed for unmapped git repo / cwd (M7)
                        return 0
                principal = AuthPrincipal(
                    client_id="cli-admin",
                    trust_ceiling="user",
                    default_scope=scope_name or "personal",
                    can_write=True,
                    can_assert=True,
                    conversation_id=None,
                    is_admin=True,
                )
                res = render_brief(db, principal, scope=scope_name)
                _print_json(res)
                return 0
            finally:
                db.close()

        if args.cmd == "proposals":
            db = Database(config)
            db.open()
            try:
                principal = AuthPrincipal(
                    client_id="cli-admin",
                    trust_ceiling="user",
                    default_scope=None,
                    can_write=True,
                    can_assert=True,
                    conversation_id=None,
                    is_admin=True,
                )
                res = list_facts_and_proposals(db, principal, scope=args.scope)
                _print_json({"proposals": res["proposals"]})
                return 0
            finally:
                db.close()

        if args.cmd == "pin":
            online = _try_admin_http(config, "pin", {"scope": args.scope, "key": args.key, "pinned": not args.unpin})
            if online is not None:
                _print_json(online)
                return 0
            res = _run_offline_locked(config, lambda db: pin_fact(db, args.scope, args.key, not args.unpin))
            _print_json(res)
            return 0

        if args.cmd in ("confirm", "reject"):
            payload = {"proposal_seq": args.proposal_seq, "reason": args.reason}
            online = _try_admin_http(config, args.cmd, payload)
            if online is not None:
                _print_json(online)
                return 0
            verdict = "approved" if args.cmd == "confirm" else "rejected"
            res = _run_offline_locked(config, lambda db: resolve_proposal(db, args.proposal_seq, verdict, reason=args.reason))
            _print_json(res)
            return 0

        if args.cmd == "redact":
            online = _try_admin_http(config, "redact", {"seq": args.seq, "reason": args.reason})
            if online is not None:
                _print_json(online)
                return 0
            res = _run_offline_locked(config, lambda db: redact_event(db, args.seq, args.reason))
            _print_json(res)
            return 0

        if args.cmd == "purge":
            online = _try_admin_http(config, "purge", {"seqs": args.seqs})
            if online is not None:
                _print_json(online)
                return 0
            res = _run_offline_locked(config, lambda db: purge_events(db, args.seqs))
            _print_json(res)
            return 0

        if args.cmd == "rebuild":
            online = _try_admin_http(config, "rebuild", {})
            if online is not None:
                _print_json(online)
                return 0

            def _do_rebuild(db: Database) -> dict[str, int]:
                with db.write_tx() as conn:
                    return rebuild_derived(conn)

            res = _run_offline_locked(config, _do_rebuild)
            _print_json(res)
            return 0

        if args.cmd == "backup":
            db = Database(config)
            db.open()
            try:
                out = db.backup(Path(args.dest))
                _print_json({"backup_path": str(out)})
                return 0
            finally:
                db.close()

        if args.cmd == "index-vectors":
            online = _try_admin_http(
                config,
                "sync",
                {"sync_files": False, "ingest_source": None, "index_vectors": True},
            )
            if online is not None:
                _print_json(online)
                return 0

            def _do_vec(db: Database) -> dict[str, int]:
                emb = OnnxBgeSmallEmbedder(cache_dir=config.home / "models")
                vi = VectorIndex(db, emb)
                n = vi.index_missing()
                return {"indexed_count": n, "total_vectors": len(vi._seqs)}

            res = _run_offline_locked(config, _do_vec)
            _print_json(res)
            return 0

        if args.cmd == "sync-files":
            online = _try_admin_http(
                config,
                "sync",
                {
                    "sync_files": True,
                    "ingest_source": None,
                    "index_vectors": True,
                    "workspace_root": args.workspace_root,
                },
            )
            if online is not None:
                _print_json(online)
                return 0

            def _do_sync(db: Database) -> dict[str, Any]:
                extra = []
                if args.workspace_root:
                    extra.append(("global", Path(args.workspace_root), False))
                return sync_registered_scopes(db, extra_roots=extra)

            res = _run_offline_locked(config, _do_sync)
            _print_json(res)
            return 0

        if args.cmd == "ingest":
            online = _try_admin_http(
                config,
                "sync",
                {
                    "sync_files": False,
                    "ingest_source": args.source,
                    "index_vectors": False,
                    "workspace_root": args.workspace_root,
                    "max_events": args.max_events,
                },
            )
            if online is not None:
                _print_json(online)
                return 0

            ws_root = Path(args.workspace_root) if args.workspace_root else None

            def _do_ingest(db: Database) -> dict[str, Any]:
                out: dict[str, Any] = {}
                if args.source in ("all", "claude"):
                    out["claude"] = ingest_claude_dir(db, workspace_root=ws_root, max_events=args.max_events)
                if args.source in ("all", "codex"):
                    out["codex"] = ingest_codex_dir(db, workspace_root=ws_root, max_events=args.max_events)
                if args.source in ("all", "t3"):
                    out["t3"] = ingest_t3_dir(db, workspace_root=ws_root, max_events=args.max_events)
                return out

            res = _run_offline_locked(config, _do_ingest)
            _print_json(res)
            return 0

        if args.cmd == "sync-all":
            online = _try_admin_http(
                config,
                "sync",
                {
                    "sync_files": True,
                    "ingest_source": "all",
                    "index_vectors": True,
                    "workspace_root": args.workspace_root,
                    "max_events": args.max_events,
                },
            )
            if online is not None:
                _print_json(online)
                return 0

            ws_root = Path(args.workspace_root) if args.workspace_root else None

            def _do_all(db: Database) -> dict[str, Any]:
                extra = [("global", ws_root, False)] if (ws_root and ws_root.exists()) else []
                sres = sync_registered_scopes(db, extra_roots=extra)
                ing = {
                    "claude": ingest_claude_dir(db, workspace_root=ws_root, max_events=args.max_events),
                    "codex": ingest_codex_dir(db, workspace_root=ws_root, max_events=args.max_events),
                    "t3": ingest_t3_dir(db, workspace_root=ws_root, max_events=args.max_events),
                }
                emb = OnnxBgeSmallEmbedder(cache_dir=config.home / "models")
                vi = VectorIndex(db, emb)
                newly = vi.index_missing(kinds=("note", "decision", "episode", "doc"))
                return {
                    "sync_files": sres.get("counts", {}),
                    "ingest": ing,
                    "vectors_newly_indexed": newly,
                    "total_vectors": len(vi._seqs),
                }

            res = _run_offline_locked(config, _do_all)
            _print_json(res)
            return 0

        if args.cmd == "shutdown":
            online = _try_admin_http(config, "shutdown", {})
            if online is None:
                _print_json({"status": "not_running"})
            else:
                _print_json(online)
            return 0

    except (MemdError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
