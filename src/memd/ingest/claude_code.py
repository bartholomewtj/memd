"""Claude Code JSONL transcript tailer (~/.claude/projects/**/*.jsonl) with post-external-tool taint tracking."""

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


def _extract_text_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return []


def ingest_claude_file(
    db: Database,
    path: Path,
    *,
    workspace_root: Path | None = None,
    max_events: int = MAX_EVENTS_PER_TICK,
) -> dict[str, int]:
    """Tail one Claude Code JSONL file up to max_events with quick open-read-close."""
    if is_memd_blocked_path(str(path)):
        return {"inserted": 0, "skipped_blocked": 1, "skipped_purged": 0, "skipped_dup": 0}

    source_key = f"claude:{path.resolve()}"
    byte_offset, _ = get_cursor(db, source_key)
    lines, new_offset, file_size = read_complete_lines_chunk(path, byte_offset)
    if not lines:
        if file_size < byte_offset:
            save_cursor(db, source_key, 0, file_size, None)
        return {"inserted": 0, "skipped_blocked": 0, "skipped_purged": 0, "skipped_dup": 0}

    # Check if this session already saw an external/network tool in earlier ingested events
    session_tainted: dict[str, bool] = {}
    tool_id_to_name: dict[str, str] = {}
    items: list[IngestItem] = []
    processed_offset = byte_offset

    for line_offset, raw_line in lines:
        if len(items) >= max_events:
            break
        processed_offset = line_offset + len(raw_line.encode("utf-8")) + 1
        try:
            ev = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        etype = str(ev.get("type", ""))
        if etype not in ("user", "assistant"):
            continue

        sid = str(ev.get("sessionId") or path.stem)
        msg_id = str(ev.get("uuid") or f"off{line_offset}")
        ts = str(ev.get("timestamp") or utc_now_iso())
        scope = resolve_ingest_scope(db, ev.get("cwd"), workspace_root=workspace_root)
        if scope is None:
            continue

        if sid not in session_tainted:
            ro = db.open_ro()
            try:
                trow = ro.execute(
                    "SELECT 1 FROM events WHERE session_id = ? AND origin_role = 'assistant_tainted' LIMIT 1",
                    (f"claude:{sid}",),
                ).fetchone()
                session_tainted[sid] = trow is not None
            finally:
                ro.close()

        msg = ev.get("message") or {}
        blocks = _extract_text_blocks(msg.get("content"))

        for bidx, blk in enumerate(blocks):
            if len(items) >= max_events:
                break
            btype = str(blk.get("type", ""))

            if btype == "tool_use":
                tname = str(blk.get("name", ""))
                tid = str(blk.get("id", ""))
                if tid:
                    tool_id_to_name[tid] = tname
                if is_external_network_tool(tname):
                    session_tainted[sid] = True
                continue

            if btype == "tool_result":
                tid = str(blk.get("tool_use_id", ""))
                tname = tool_id_to_name.get(tid, "")
                if is_external_network_tool(tname):
                    session_tainted[sid] = True
                raw_c = blk.get("content")
                if isinstance(raw_c, list):
                    txt = "\n".join(str(x.get("text", "")) for x in raw_c if isinstance(x, dict))
                else:
                    txt = str(raw_c or "")
                if not txt.strip() or is_memd_echo(txt, tool_name=tname):
                    continue
                body = redact_and_truncate_tool(txt, db.redact_key)
                items.append(
                    IngestItem(
                        ingest_key=f"claude:{sid}:{msg_id}:tr{bidx}",
                        ts=ts,
                        scope=scope,
                        client_id="ingest-claude",
                        session_id=f"claude:{sid}",
                        trust="external",
                        kind="tool",
                        origin_role="tool_result",
                        body=body,
                        source_uri=str(path),
                        source_offset=line_offset,
                    )
                )
                continue

            if btype == "text":
                txt = str(blk.get("text", "")).strip()
                if not txt or is_memd_echo(txt):
                    continue
                if etype == "user":
                    if looks_like_external_paste(txt):
                        trust = "external"
                        role = "external_turn"
                    else:
                        # H4: Human transcript turn -> 'agent', NEVER 'user'!
                        trust = "agent"
                        role = "human_turn"
                else:
                    if session_tainted.get(sid, False):
                        trust = "agent_tainted"
                        role = "assistant_tainted"
                    else:
                        trust = "agent"
                        role = "assistant"
                body = redact_turn(txt, db.redact_key, trust=trust)
                items.append(
                    IngestItem(
                        ingest_key=f"claude:{sid}:{msg_id}:t{bidx}",
                        ts=ts,
                        scope=scope,
                        client_id="ingest-claude",
                        session_id=f"claude:{sid}",
                        trust=trust,
                        kind="turn",
                        origin_role=role,
                        body=body,
                        source_uri=str(path),
                        source_offset=line_offset,
                    )
                )

    stats = insert_ingested_items(db, items)
    final_offset = min(new_offset, processed_offset) if len(items) >= max_events else new_offset
    save_cursor(db, source_key, final_offset, file_size, stats["last_seq"] or None)
    return stats


def ingest_claude_dir(
    db: Database,
    projects_dir: Path | None = None,
    *,
    workspace_root: Path | None = None,
    max_events: int = MAX_EVENTS_PER_TICK,
) -> dict[str, int]:
    root = projects_dir or (Path.home() / ".claude" / "projects")
    totals = {"files": 0, "inserted": 0, "skipped_purged": 0, "skipped_dup": 0, "skipped_blocked": 0}
    if not root.exists():
        return totals
    remaining = max_events
    for jf in sorted(root.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        if remaining <= 0:
            break
        res = ingest_claude_file(db, jf, workspace_root=workspace_root, max_events=remaining)
        totals["files"] += 1
        for k in ("inserted", "skipped_purged", "skipped_dup", "skipped_blocked"):
            totals[k] += int(res.get(k, 0))
        remaining -= int(res.get("inserted", 0))
    return totals
