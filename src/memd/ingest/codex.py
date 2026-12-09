"""Codex CLI session JSONL tailer (~/.codex/sessions/**/*.jsonl) with non-laundering trust lattice."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from memd.db import Database, utc_now_iso
from memd.ingest.common import (
    MAX_EVENTS_PER_TICK,
    IngestItem,
    get_cursor,
    insert_ingested_items,
    is_external_network_tool,
    is_memd_blocked_path,
    is_memd_echo,
    looks_like_external_paste,
    read_complete_lines_chunk,
    redact_and_truncate_tool,
    redact_turn,
    resolve_ingest_scope,
    save_cursor,
)


def _extract_codex_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                t = b.get("text") or b.get("input_text") or b.get("output_text")
                if t:
                    parts.append(str(t))
        return "\n".join(parts)
    return ""


def ingest_codex_file(
    db: Database,
    path: Path,
    *,
    workspace_root: Path | None = None,
    max_events: int = MAX_EVENTS_PER_TICK,
) -> dict[str, int]:
    if is_memd_blocked_path(str(path)):
        return {"inserted": 0, "skipped_blocked": 1, "skipped_purged": 0, "skipped_dup": 0}

    source_key = f"codex:{path.resolve()}"
    byte_offset, _ = get_cursor(db, source_key)
    lines, new_offset, file_size = read_complete_lines_chunk(path, byte_offset)
    if not lines:
        if file_size < byte_offset:
            save_cursor(db, source_key, 0, file_size, None)
        return {"inserted": 0, "skipped_blocked": 0, "skipped_purged": 0, "skipped_dup": 0}

    sid = path.stem
    cwd: str | None = None
    tainted = False
    call_names: dict[str, str] = {}
    items: list[IngestItem] = []
    processed_offset = byte_offset

    # Recover prior taint state for this session if continuing mid-file
    ro = db.open_ro()
    try:
        trow = ro.execute(
            "SELECT 1 FROM events WHERE session_id = ? AND origin_role = 'assistant_tainted' LIMIT 1",
            (f"codex:{sid}",),
        ).fetchone()
        tainted = trow is not None
    finally:
        ro.close()

    for idx, (line_offset, raw_line) in enumerate(lines):
        if len(items) >= max_events:
            break
        processed_offset = line_offset + len(raw_line.encode("utf-8")) + 1
        try:
            ev = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        ts = str(ev.get("timestamp") or utc_now_iso())
        etype = str(ev.get("type", ""))
        payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else ev

        if etype == "session_meta":
            if payload.get("id"):
                sid = str(payload["id"])
            if payload.get("cwd"):
                cwd = str(payload["cwd"])
            continue

        scope = resolve_ingest_scope(db, cwd, workspace_root=workspace_root)
        if scope is None:
            continue

        ptype = str(payload.get("type", etype))
        msg_id = str(payload.get("id") or payload.get("call_id") or f"off{line_offset}_{idx}")

        if ptype in ("function_call", "custom_tool_call", "mcp_tool_call"):
            tname = str(payload.get("name") or payload.get("tool") or "")
            cid = str(payload.get("call_id") or msg_id)
            call_names[cid] = tname
            if is_external_network_tool(tname):
                tainted = True
            continue

        if ptype in ("function_call_output", "custom_tool_call_output"):
            cid = str(payload.get("call_id") or "")
            tname = call_names.get(cid, "")
            if is_external_network_tool(tname):
                tainted = True
            txt = str(payload.get("output") or "").strip()
            if not txt or is_memd_echo(txt, tool_name=tname):
                continue
            items.append(
                IngestItem(
                    ingest_key=f"codex:{sid}:{msg_id}:out",
                    ts=ts,
                    scope=scope,
                    client_id="ingest-codex",
                    session_id=f"codex:{sid}",
                    trust="external",
                    kind="tool",
                    origin_role="tool_result",
                    body=redact_and_truncate_tool(txt, db.redact_key),
                    source_uri=str(path),
                    source_offset=line_offset,
                )
            )
            continue

        if ptype == "message":
            role_raw = str(payload.get("role", ""))
            txt = _extract_codex_text(payload.get("content")).strip()
            if not txt or is_memd_echo(txt):
                continue
            if role_raw == "user":
                if looks_like_external_paste(txt):
                    trust, role = "external", "external_turn"
                else:
                    trust, role = "agent", "human_turn"
            elif role_raw == "assistant":
                trust = "agent_tainted" if tainted else "agent"
                role = "assistant_tainted" if tainted else "assistant"
            else:
                continue
            items.append(
                IngestItem(
                    ingest_key=f"codex:{sid}:{msg_id}:m",
                    ts=ts,
                    scope=scope,
                    client_id="ingest-codex",
                    session_id=f"codex:{sid}",
                    trust=trust,
                    kind="turn",
                    origin_role=role,
                    body=redact_turn(txt, db.redact_key, trust=trust),
                    source_uri=str(path),
                    source_offset=line_offset,
                )
            )

    stats = insert_ingested_items(db, items)
    final_offset = min(new_offset, processed_offset) if len(items) >= max_events else new_offset
    save_cursor(db, source_key, final_offset, file_size, stats["last_seq"] or None)
    return stats


def ingest_codex_dir(
    db: Database,
    sessions_dir: Path | None = None,
    *,
    workspace_root: Path | None = None,
    max_events: int = MAX_EVENTS_PER_TICK,
) -> dict[str, int]:
    root = sessions_dir or (Path.home() / ".codex" / "sessions")
    totals = {"files": 0, "inserted": 0, "skipped_purged": 0, "skipped_dup": 0, "skipped_blocked": 0}
    if not root.exists():
        return totals
    remaining = max_events
    for jf in sorted(root.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        if remaining <= 0:
            break
        res = ingest_codex_file(db, jf, workspace_root=workspace_root, max_events=remaining)
        totals["files"] += 1
        for k in ("inserted", "skipped_purged", "skipped_dup", "skipped_blocked"):
            totals[k] += int(res.get(k, 0))
        remaining -= int(res.get("inserted", 0))
    return totals
