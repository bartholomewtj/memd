"""Stdlib-only stdio MCP proxy -> memd Streamable HTTP daemon with instance_id verification and detached Windows spawn."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _load_run_info(home: Path) -> dict[str, Any] | None:
    p = home / "memd.run.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _verify_health(port: int, expected_instance_id: str, timeout: float = 1.5) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("status") == "ok" and data.get("instance_id") == expected_instance_id
    except Exception:
        return False


def _spawn_detached_daemon(
    home: Path,
    tokens_dir: Path,
    secrets_dir: Path,
    port: int,
    enable_vectors: bool,
    sync_interval: int = 0,
    workspace_root: str | None = None,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "memd.cli",
        "--home",
        str(home),
        "--tokens-dir",
        str(tokens_dir),
        "--secrets-dir",
        str(secrets_dir),
        "daemon",
        "--port",
        str(port),
    ]
    if enable_vectors:
        cmd.append("--vectors")
    if sync_interval > 0:
        cmd.extend(["--sync-interval", str(sync_interval)])
    if workspace_root:
        cmd.extend(["--workspace-root", str(workspace_root)])

    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_BREAKAWAY_FROM_JOB = 0x01000000
        kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB
    else:
        kwargs["start_new_session"] = True

    try:
        subprocess.Popen(cmd, **kwargs)
    except OSError:
        if os.name == "nt":
            # Fallback without CREATE_BREAKAWAY_FROM_JOB if job object forbids breakaway
            kwargs["creationflags"] = 0x00000008 | 0x00000200
            subprocess.Popen(cmd, **kwargs)
        else:
            raise


def ensure_daemon(
    home: Path,
    tokens_dir: Path,
    secrets_dir: Path,
    *,
    port: int | None = None,
    enable_vectors: bool = False,
    sync_interval: int = 0,
    workspace_root: str | None = None,
    auto_start: bool = True,
    wait_seconds: float = 10.0,
) -> tuple[int, str]:
    """Verify running daemon instance_id matches memd.run.json (H/M transport guard), or spawn detached daemon."""
    info = _load_run_info(home)
    if info and info.get("status") == "ready":
        p = int(info["port"])
        iid = str(info["instance_id"])
        if _verify_health(p, iid):
            return p, iid

    if not auto_start:
        raise RuntimeError(f"memd daemon not running or instance_id mismatch in {home / 'memd.run.json'}")

    spawn_port = port if port is not None else int(os.environ.get("MEMD_PORT", "8795"))
    _spawn_detached_daemon(
        home,
        tokens_dir,
        secrets_dir,
        spawn_port,
        enable_vectors,
        sync_interval=sync_interval,
        workspace_root=workspace_root,
    )

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        time.sleep(0.1)
        info = _load_run_info(home)
        if info and info.get("status") == "ready":
            p = int(info["port"])
            iid = str(info["instance_id"])
            if _verify_health(p, iid):
                return p, iid
    raise RuntimeError(f"Timed out waiting for memd daemon in {home}")


def forward_jsonrpc(
    port: int,
    instance_id: str,
    token: str,
    payload_bytes: bytes,
    *,
    conversation_id: str | None = None,
    timeout: float = 30.0,
) -> bytes | None:
    """Forward one JSON-RPC message over Streamable HTTP POST /mcp/ after verifying instance_id."""
    if not _verify_health(port, instance_id, timeout=1.5):
        raise RuntimeError("Daemon instance_id verification failed; refusing to transmit bearer token")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": f"Bearer {token}",
    }
    if conversation_id:
        headers["X-Memd-Conversation-Id"] = conversation_id

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/mcp/",
        data=payload_bytes,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status == 202:
            return None
        body = resp.read().strip()
        return body if body else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="memd stdio-to-Streamable-HTTP MCP shim")
    parser.add_argument("--client", required=True, help="Registered client_id (reads <tokens-dir>/<client>.token)")
    parser.add_argument("--home", default=os.environ.get("MEMD_HOME"), help="MEMD_HOME directory")
    parser.add_argument("--tokens-dir", default=os.environ.get("MEMD_TOKENS_DIR"), help="Tokens directory")
    parser.add_argument("--secrets-dir", default=os.environ.get("MEMD_SECRETS_DIR"), help="Secrets directory")
    parser.add_argument("--port", type=int, default=None, help="Port when spawning daemon")
    parser.add_argument("--conversation-id", default=os.environ.get("MEMD_CONVERSATION_ID"), help="Stable harness conversation_id")
    parser.add_argument("--vectors", action="store_true", default=os.environ.get("MEMD_VECTORS", "0") == "1")
    parser.add_argument("--sync-interval", type=int, default=int(os.environ.get("MEMD_SYNC_INTERVAL", "0") or 0))
    parser.add_argument("--workspace-root", default=os.environ.get("MEMD_WORKSPACE_ROOT"))
    parser.add_argument("--no-autostart", action="store_true", help="Do not spawn daemon if unreachable")
    args = parser.parse_args(argv)

    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".local" / "share"))
    home = Path(args.home or (local_app / "memd" / "default"))
    tokens_dir = Path(args.tokens_dir or (Path.home() / ".tokens" / "memd"))
    secrets_dir = Path(args.secrets_dir or (Path.home() / ".secrets" / "memd"))

    tok_path = tokens_dir / f"{args.client}.token"
    if not tok_path.exists():
        print(f"memd shim error: missing client token {tok_path}", file=sys.stderr)
        return 2
    token = tok_path.read_text(encoding="utf-8").strip()

    try:
        port, instance_id = ensure_daemon(
            home,
            tokens_dir,
            secrets_dir,
            port=args.port,
            enable_vectors=args.vectors,
            sync_interval=args.sync_interval,
            workspace_root=args.workspace_root,
            auto_start=not args.no_autostart,
        )
    except Exception as exc:
        print(f"memd shim startup error: {exc}", file=sys.stderr)
        return 1

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        raw_line = stdin.readline()
        if not raw_line:
            break
        line = raw_line.strip()
        if not line:
            continue

        # Refresh port/instance_id if daemon restarted mid-session
        if not _verify_health(port, instance_id, timeout=1.0):
            try:
                port, instance_id = ensure_daemon(
                    home,
                    tokens_dir,
                    secrets_dir,
                    port=args.port,
                    enable_vectors=args.vectors,
                    sync_interval=args.sync_interval,
                    workspace_root=args.workspace_root,
                    auto_start=not args.no_autostart,
                )
            except Exception as exc:
                err_id = None
                try:
                    err_id = json.loads(line.decode("utf-8")).get("id")
                except Exception:
                    pass
                if err_id is not None:
                    err_resp = json.dumps(
                        {"jsonrpc": "2.0", "id": err_id, "error": {"code": -32000, "message": str(exc)}}
                    ).encode("utf-8")
                    stdout.write(err_resp + b"\n")
                    stdout.flush()
                continue

        try:
            resp_bytes = forward_jsonrpc(
                port,
                instance_id,
                token,
                line,
                conversation_id=args.conversation_id,
            )
            if resp_bytes:
                # Ensure single newline-delimited JSON line
                stdout.write(resp_bytes.replace(b"\n", b" ") + b"\n")
                stdout.flush()
        except urllib.error.HTTPError as exc:
            err_id = None
            try:
                err_id = json.loads(line.decode("utf-8")).get("id")
            except Exception:
                pass
            if err_id is not None:
                detail = exc.read().decode("utf-8", errors="replace")
                err_resp = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": err_id,
                        "error": {"code": -32001, "message": f"HTTP {exc.code}: {detail}"},
                    }
                ).encode("utf-8")
                stdout.write(err_resp + b"\n")
                stdout.flush()
        except Exception as exc:
            err_id = None
            try:
                err_id = json.loads(line.decode("utf-8")).get("id")
            except Exception:
                pass
            if err_id is not None:
                err_resp = json.dumps(
                    {"jsonrpc": "2.0", "id": err_id, "error": {"code": -32002, "message": str(exc)}}
                ).encode("utf-8")
                stdout.write(err_resp + b"\n")
                stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
