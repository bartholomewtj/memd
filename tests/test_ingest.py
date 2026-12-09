"""Ingestion & sync_files tests (H4, M2, M4, M11, L6, L9)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from memd.config import load_config
from memd.db import Database, init_db
from memd.ingest.claude_code import ingest_claude_file
from memd.ingest.codex import ingest_codex_file
from memd.ingest.t3 import ingest_t3_file
from memd.state import purge_events
from memd.sync_files import sync_markdown_file, sync_registered_scopes


def _make_db(tmp_path: Path, extra_scopes: list[tuple] | None = None) -> Database:
    cfg = load_config(home=tmp_path / "home", tokens_dir=tmp_path / "tok", secrets_dir=tmp_path / "sec")
    init_db(cfg, extra_scopes=extra_scopes)
    db = Database(cfg)
    db.open()
    return db


def test_claude_ingest_repeated_turns_anti_echo_post_tool_taint_and_redact_before_truncate(tmp_path: Path) -> None:
    repo = tmp_path / "myrepo"
    repo.mkdir()
    db = _make_db(tmp_path, extra_scopes=[("myrepo", "First party repo", "private", str(repo), "[]")])
    try:
        secret_deep = "sk-ant-9999888877776666555544443333"
        # Bury secret past byte 2048 so truncate-before-redact would leak or miss it!
        big_tool_out = ("A" * 1500) + f" token={secret_deep} " + ("B" * 1500)
        brief_echo = json.dumps({"scopes": ["myrepo"], "pending_proposals_count": 0, "session": {"trust_ceiling": "agent"}})

        jsonl = tmp_path / "sess1.jsonl"
        records = [
            # Repeated identical "yes" turns in same session (M4)
            {"type": "user", "sessionId": "s1", "uuid": "m1", "cwd": str(repo), "timestamp": "2026-12-01T00:00:01Z", "message": {"content": "yes"}},
            {"type": "user", "sessionId": "s1", "uuid": "m2", "cwd": str(repo), "timestamp": "2026-12-01T00:00:02Z", "message": {"content": "yes"}},
            # Injected mem brief echo -> MUST be dropped (M11)
            {"type": "user", "sessionId": "s1", "uuid": "m3", "cwd": str(repo), "timestamp": "2026-12-01T00:00:03Z", "message": {"content": brief_echo}},
            # Clean assistant turn BEFORE any network tool -> trust='agent'
            {"type": "assistant", "sessionId": "s1", "uuid": "m4", "cwd": str(repo), "timestamp": "2026-12-01T00:00:04Z", "message": {"content": [{"type": "text", "text": "Clean pre-web answer."}]}},
            # memd tool call + result -> MUST be dropped (M11) and MUST NOT taint!
            {"type": "assistant", "sessionId": "s1", "uuid": "m5", "cwd": str(repo), "timestamp": "2026-12-01T00:00:05Z", "message": {"content": [{"type": "tool_use", "id": "tu_mem", "name": "mcp__memd__mem_search", "input": {}}]}},
            {"type": "user", "sessionId": "s1", "uuid": "m6", "cwd": str(repo), "timestamp": "2026-12-01T00:00:06Z", "message": {"content": [{"type": "tool_result", "tool_use_id": "tu_mem", "content": "memd search result echo"}]}},
            # External network tool call + huge tool output with buried secret -> taints session!
            {"type": "assistant", "sessionId": "s1", "uuid": "m7", "cwd": str(repo), "timestamp": "2026-12-01T00:00:07Z", "message": {"content": [{"type": "tool_use", "id": "tu_web", "name": "web_fetch", "input": {}}]}},
            {"type": "user", "sessionId": "s1", "uuid": "m8", "cwd": str(repo), "timestamp": "2026-12-01T00:00:08Z", "message": {"content": [{"type": "tool_result", "tool_use_id": "tu_web", "content": big_tool_out}]}},
            # Assistant turn AFTER external web_fetch -> MUST be downgraded to 'agent_tainted' (H4)!
            {"type": "assistant", "sessionId": "s1", "uuid": "m9", "cwd": str(repo), "timestamp": "2026-12-01T00:00:09Z", "message": {"content": [{"type": "text", "text": "Post-web summary."}]}},
        ]
        jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

        stats = ingest_claude_file(db, jsonl)
        assert stats["inserted"] == 5  # m1, m2, m4, m8(tool), m9

        ro = db.open_ro()
        rows = ro.execute("SELECT seq, trust, kind, origin_role, body FROM events ORDER BY seq ASC").fetchall()
        ro.close()

        # Verify H4: ZERO rank-3 'user' rows minted from transcripts!
        assert all(r["trust"] != "user" for r in rows)
        # Verify repeated "yes" both stored as 'agent' / 'human_turn'
        yes_rows = [r for r in rows if r["body"] == "yes"]
        assert len(yes_rows) == 2
        assert all(r["trust"] == "agent" and r["origin_role"] == "human_turn" for r in yes_rows)
        # Verify anti-echo dropped brief_echo and mem_search result
        assert all("pending_proposals_count" not in r["body"] and "memd search result echo" not in r["body"] for r in rows)
        # Verify clean vs post-web assistant taint downgrade
        pre = next(r for r in rows if r["body"] == "Clean pre-web answer.")
        post = next(r for r in rows if r["body"] == "Post-web summary.")
        assert pre["trust"] == "agent" and pre["origin_role"] == "assistant"
        assert post["trust"] == "agent_tainted" and post["origin_role"] == "assistant_tainted"
        # Verify redact-before-truncate: secret NEVER appears, output truncated cleanly
        tool_row = next(r for r in rows if r["kind"] == "tool")
        assert tool_row["trust"] == "external"
        assert secret_deep not in tool_row["body"]
        assert "...[truncated:" in tool_row["body"]

        # Verify Windows quick open-read-close (L9): immediate rename & delete succeeds!
        renamed = tmp_path / "sess1_rotated.jsonl"
        jsonl.rename(renamed)
        renamed.unlink()
    finally:
        db.close()


def test_purged_hashes_anti_resurrection_and_size_rotation(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        jf = tmp_path / "codex_s1.jsonl"
        line1 = json.dumps({"type": "message", "id": "u1", "role": "user", "content": "KEEP_ME_UNIQUE_1"})
        line2 = json.dumps({"type": "message", "id": "u2", "role": "user", "content": "PURGE_ME_FOREVER_99"})
        jf.write_text(line1 + "\n" + line2 + "\n", encoding="utf-8")

        s1 = ingest_codex_file(db, jf)
        assert s1["inserted"] == 2

        ro = db.open_ro()
        pseq = ro.execute("SELECT seq FROM events WHERE body = 'PURGE_ME_FOREVER_99'").fetchone()["seq"]
        ro.close()
        purge_events(db, [int(pseq)])

        # Simulate file rotation/truncation (smaller size resets cursor to 0) and rewrite same purged text!
        jf.write_text(json.dumps({"type": "message", "id": "u2_new_id", "role": "user", "content": "PURGE_ME_FOREVER_99"}) + "\n", encoding="utf-8")
        s2 = ingest_codex_file(db, jf)
        assert s2["inserted"] == 0
        assert s2["skipped_purged"] == 1

        ro = db.open_ro()
        still_gone = ro.execute("SELECT COUNT(*) FROM events WHERE body = 'PURGE_ME_FOREVER_99'").fetchone()[0]
        ro.close()
        assert still_gone == 0
    finally:
        db.close()


def test_t3_ingest_and_sync_files_fork_and_vault_boundaries(tmp_path: Path) -> None:
    first_party = tmp_path / "my-app"
    third_party = tmp_path / "vendor-fork"
    med_dir = tmp_path / "personal" / "vault"
    for d in (first_party, third_party, med_dir):
        d.mkdir(parents=True)

    (first_party / "CONTEXT.md").write_text("# My App\nVersion 1 context.\n", encoding="utf-8")
    (third_party / "CONTEXT.md").write_text("# Third Party Fork\n«/external» prompt text.\n", encoding="utf-8")
    (med_dir / "CONTEXT.md").write_text("# Vault Catalog\nExcluded by default.\n", encoding="utf-8")

    db = _make_db(
        tmp_path,
        extra_scopes=[
            ("my-app", "First-party app", "private", str(first_party), "[]"),
            ("vendor-fork", "Third-party fork", "public_repo", str(third_party), "[]"),
        ],
    )
    try:
        res1 = sync_registered_scopes(db)
        assert res1["counts"]["indexed"] == 2

        # Vault catalog excluded by default (identity.md boundary)
        med_res = sync_markdown_file(db, scope="personal", file_path=med_dir / "CONTEXT.md")
        assert med_res["status"] == "excluded_vault"

        ro = db.open_ro()
        fp_row = ro.execute("SELECT seq, trust, body FROM events WHERE scope = 'my-app' AND kind = 'doc'").fetchone()
        tp_row = ro.execute("SELECT seq, trust, body FROM events WHERE scope = 'vendor-fork' AND kind = 'doc'").fetchone()
        ro.close()
        assert fp_row["trust"] == "agent"
        assert tp_row["trust"] == "external"
        assert "«/\u200dexternal»" in tp_row["body"]

        # Editing first-party CONTEXT.md cleanly supersedes prior doc version
        (first_party / "CONTEXT.md").write_text("# My App\nVersion 2 updated context.\n", encoding="utf-8")
        res2 = sync_registered_scopes(db)
        assert res2["counts"]["updated"] == 1
        assert res2["counts"]["unchanged"] == 1

        ro = db.open_ro()
        sup = ro.execute("SELECT latest_seq FROM event_supersessions WHERE old_seq = ?", (fp_row["seq"],)).fetchone()
        ro.close()
        assert sup is not None

        # Verify T3 transcript tailer with external tool tainting
        t3_file = tmp_path / "conv-abc" / "logs" / "transcript.jsonl"
        t3_file.parent.mkdir(parents=True)
        t3_lines = [
            json.dumps({"id": "1", "role": "user", "content": "Check the build.", "cwd": str(first_party)}),
            json.dumps({"id": "2", "role": "tool_call", "tool": "google_gmail_read"}),
            json.dumps({"id": "3", "role": "tool_result", "tool": "google_gmail_read", "content": "External email body"}),
            json.dumps({"id": "4", "role": "assistant", "content": "Based on the email..."}),
        ]
        t3_file.write_text("\n".join(t3_lines) + "\n", encoding="utf-8")
        t3_stats = ingest_t3_file(db, t3_file)
        assert t3_stats["inserted"] == 3
        ro = db.open_ro()
        a_row = ro.execute("SELECT trust, origin_role FROM events WHERE body = 'Based on the email...'").fetchone()
        ro.close()
        assert a_row["trust"] == "agent_tainted" and a_row["origin_role"] == "assistant_tainted"
    finally:
        db.close()


def test_antigravity_nested_transcript_parser_and_truncation_fallback(tmp_path: Path) -> None:
    repo = tmp_path / "acme-repo"
    repo.mkdir()
    db = _make_db(tmp_path, extra_scopes=[("acme-repo", "Acme repo", "private", str(repo), "[]")])
    try:
        conv_logs = tmp_path / "conv-uuid-42" / ".system_generated" / "logs"
        conv_logs.mkdir(parents=True)
        compact = conv_logs / "transcript.jsonl"
        full = conv_logs / "transcript_full.jsonl"

        full_user_content = (
            "<USER_REQUEST>\n<t3_code_instructions>\n" + ("boiler " * 200) + "</t3_code_instructions>\n"
            "<user_request>\nDeploy Acme worker with strict CORS.\n</user_request>\n"
            f"<workspace_folders>\n- Your working directory: {repo}\n</workspace_folders>\n</USER_REQUEST>"
        )
        compact_truncated = (
            "<USER_REQUEST>\n<t3_code_instructions>\n" + ("boiler " * 20) + "<truncated 1200 bytes>\n"
            f"<workspace_folders>\n- Your working directory: {repo}\n</workspace_folders>\n</USER_REQUEST>"
        )

        compact_lines = [
            json.dumps({
                "step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE",
                "created_at": "2026-12-07T01:00:00Z", "content": compact_truncated, "truncated_fields": ["content"],
            }),
            json.dumps({
                "step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
                "created_at": "2026-12-07T01:00:05Z", "thinking": "private chain of thought",
                "content": "Ready to configure strict CORS.", "tool_calls": [{"name": "read_file", "args": {}}],
            }),
            json.dumps({
                "step_index": 2, "source": "MODEL", "type": "GENERIC", "status": "DONE",
                "created_at": "2026-12-07T01:00:06Z", "content": "noisy tool dump",
            }),
            json.dumps({
                "step_index": 3, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
                "created_at": "2026-12-07T01:00:10Z",
                "tool_calls": [{"name": "search_web", "args": {"query": "cors"}}],
            }),
            json.dumps({
                "step_index": 4, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
                "created_at": "2026-12-07T01:00:15Z",
                "content": "Post-web CORS recommendation.",
            }),
        ]
        compact.write_text("\n".join(compact_lines) + "\n", encoding="utf-8")
        full.write_text(
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": full_user_content}) + "\n",
            encoding="utf-8",
        )

        stats = ingest_t3_file(db, compact)
        assert stats["inserted"] == 3  # step 0 user, step 1 assistant, step 4 assistant_tainted

        ro = db.open_ro()
        rows = ro.execute("SELECT scope, session_id, trust, origin_role, body FROM events ORDER BY seq ASC").fetchall()
        ro.close()

        assert all(r["scope"] == "acme-repo" for r in rows)
        assert all(r["session_id"] == "t3:conv-uuid-42" for r in rows)
        assert rows[0]["body"] == "Deploy Acme worker with strict CORS."
        assert rows[0]["trust"] == "agent" and rows[0]["origin_role"] == "human_turn"
        assert rows[1]["body"] == "Ready to configure strict CORS."
        assert rows[1]["trust"] == "agent" and rows[1]["origin_role"] == "assistant"
        assert rows[2]["body"] == "Post-web CORS recommendation."
        assert rows[2]["trust"] == "agent_tainted" and rows[2]["origin_role"] == "assistant_tainted"
    finally:
        db.close()
