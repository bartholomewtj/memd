"""Transport tests: ephemeral port 0 daemon, lockfile, Host/Origin guard, restart taint survival (H2), stdio shim."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from memd.config import load_config
from memd.db import Database, ProcessLock, init_db, register_client
from memd.mcp_stdio_shim import _load_run_info, _verify_health


def _wait_ready(home: Path, timeout: float = 10.0) -> tuple[int, str]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = _load_run_info(home)
        if info and info.get("status") == "ready":
            port = int(info["port"])
            iid = str(info["instance_id"])
            if _verify_health(port, iid, timeout=1.0):
                return port, iid
        time.sleep(0.1)
    raise AssertionError(f"Daemon failed to become ready in {home}")


def _mcp_post(port: int, token: str, payload: dict, *, conv_id: str | None = None, headers_extra: dict | None = None):
    hdrs = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": f"Bearer {token}",
    }
    if conv_id:
        hdrs["X-Memd-Conversation-Id"] = conv_id
    if headers_extra:
        hdrs.update(headers_extra)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/mcp/",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _admin_post(port: int, admin_token: str, action: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/admin/{action}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {admin_token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _start_daemon_proc(home: Path, tok_dir: Path, sec_dir: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "memd.cli",
            "--home",
            str(home),
            "--tokens-dir",
            str(tok_dir),
            "--secrets-dir",
            str(sec_dir),
            "daemon",
            "--port",
            "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def test_daemon_lifecycle_security_headers_restart_taint_and_stdio_shim(tmp_path: Path) -> None:
    home = tmp_path / "home"
    tok_dir = tmp_path / "tok"
    sec_dir = tmp_path / "sec"
    cfg = load_config(home=home, tokens_dir=tok_dir, secrets_dir=sec_dir, port=0)
    init_db(cfg, extra_scopes=[("acme-ops", "Ops", "private", None, "[]")])
    db = Database(cfg)
    db.open()
    tok_agent, _ = register_client(db, "test-claude", trust_ceiling="agent", default_scope="acme-ops")
    tok_ext, _ = register_client(db, "test-ext", trust_ceiling="external", default_scope="acme-ops")
    db.close()

    admin_tok = cfg.admin_token_path.read_text(encoding="utf-8").strip()

    proc1 = _start_daemon_proc(home, tok_dir, sec_dir)
    proc2 = None
    try:
        port1, iid1 = _wait_ready(home)
        assert port1 > 0

        # 1. Lifetime ProcessLock prevents a second daemon on same MEMD_HOME
        lock_probe = ProcessLock(cfg.lock_path)
        assert lock_probe.acquire() is False

        # 2. Bad Host & Origin headers rejected with 403
        with pytest.raises(urllib.error.HTTPError) as e_host:
            _mcp_post(port1, tok_agent, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers_extra={"Host": "evil.example"})
        assert e_host.value.code == 403

        with pytest.raises(urllib.error.HTTPError) as e_orig:
            _mcp_post(
                port1,
                tok_agent,
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers_extra={"Origin": "https://evil.example"},
            )
        assert e_orig.value.code == 403

        # 3. MCP initialize + tools/list + resources/read
        st, init_resp = _mcp_post(
            port1,
            tok_agent,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
            conv_id="conv-h2",
        )
        assert st == 200 and "result" in init_resp

        _, tools_resp = _mcp_post(
            port1, tok_agent, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, conv_id="conv-h2"
        )
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert tool_names == {"mem_brief", "mem_search", "mem_read", "mem_sql", "mem_write", "mem_facts"}

        _, res_schema = _mcp_post(
            port1,
            tok_agent,
            {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "memory://schema"}},
            conv_id="conv-h2",
        )
        assert "v_events_trusted" in res_schema["result"]["contents"][0]["text"]

        # 4. External bot writes untrusted row; agent reads it (latches taint on conv-h2)
        _mcp_post(
            port1,
            tok_ext,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "mem_write",
                    "arguments": {"body": "EXTERNAL_POISON_H2", "scope": "acme-ops"},
                },
            },
            conv_id="ext-1",
        )
        _, srch_resp = _mcp_post(
            port1,
            tok_agent,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "mem_search",
                    "arguments": {"query": "EXTERNAL_POISON_H2", "scope": "acme-ops", "include_untrusted": True},
                },
            },
            conv_id="conv-h2",
        )
        srch_data = json.loads(srch_resp["result"]["content"][0]["text"])
        assert srch_data["tainted_session"] is True

        # 5. Stdio shim round-trip while daemon 1 is live
        shim = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "memd.mcp_stdio_shim",
                "--client",
                "test-claude",
                "--home",
                str(home),
                "--tokens-dir",
                str(tok_dir),
                "--secrets-dir",
                str(sec_dir),
                "--conversation-id",
                "shim-clean",
                "--no-autostart",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert shim.stdin is not None and shim.stdout is not None
            shim.stdin.write(
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 10,
                            "method": "tools/call",
                            "params": {"name": "mem_brief", "arguments": {"scope": "acme-ops"}},
                        }
                    )
                    + "\n"
                ).encode("utf-8")
            )
            shim.stdin.flush()
            out_line = shim.stdout.readline().decode("utf-8").strip()
            shim_resp = json.loads(out_line)
            brief_data = json.loads(shim_resp["result"]["content"][0]["text"])
            assert brief_data["scopes"] == ["acme-ops", "global"]
            assert brief_data["session"]["tainted"] is False
        finally:
            if shim.stdin:
                shim.stdin.close()
            shim.wait(timeout=5)

        # 6. H2 Restart-then-write taint survival: shut down daemon 1, start daemon 2!
        _admin_post(port1, admin_tok, "shutdown", {})
        proc1.wait(timeout=10)

        proc2 = _start_daemon_proc(home, tok_dir, sec_dir)
        port2, iid2 = _wait_ready(home)
        assert iid2 != iid1

        _, write_after_restart = _mcp_post(
            port2,
            tok_agent,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "mem_write",
                    "arguments": {
                        "body": "Trying to write fact after daemon restart",
                        "scope": "acme-ops",
                        "assert_facts": [{"key": "ops.hijack", "op": "set", "value": "bad"}],
                    },
                },
            },
            conv_id="conv-h2",
        )
        w_data = json.loads(write_after_restart["result"]["content"][0]["text"])
        assert w_data["trust"] == "agent_tainted"
        assert w_data["assertions"][0]["status"] == "refused"

        _admin_post(port2, admin_tok, "shutdown", {})
        proc2.wait(timeout=10)
    finally:
        for p in (proc1, proc2):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
