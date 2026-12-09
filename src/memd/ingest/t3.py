"""T3 Code / Antigravity transcript JSONL tailer with non-laundering trust lattice.

Supports both:
- Antigravity nested step format (`USER_INPUT`, `PLANNER_RESPONSE` with `tool_calls`, `created_at`, `step_index`)
  with `<t3_code_instructions>` boilerplate stripping, working-directory extraction, and sibling
  `transcript_full.jsonl` fallback for truncated user prompts.
- Legacy flat JSONL format (`role: user|assistant|tool`, `content`, `cwd`).
"""

from __future__ import annotations

import json
import re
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

_USER_REQ_RE = re.compile(r"<user_request>\s*(.*?)\s*</user_request>", re.DOTALL)
_CWD_LINE_RE = re.compile(r"-\s*Your working directory:\s*([^\r\n]+)", re.IGNORECASE)
_BOILERPLATE_BLOCKS = (
    re.compile(r"<t3_code_instructions>.*?</t3_code_instructions>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<runtime_info>.*?</runtime_info>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<workspace_folders>.*?</workspace_folders>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<SYSTEM_MESSAGE>.*?</SYSTEM_MESSAGE>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<CONTEXT_SUMMARY>.*?</CONTEXT_SUMMARY>", re.DOTALL | re.IGNORECASE),
)
_OUTER_USER_TAGS_RE = re.compile(r"</?USER_REQUEST>", re.IGNORECASE)
_TRUNC_MARKER_RE = re.compile(r"<truncated\s+\d+\s+bytes>", re.IGNORECASE)


def _derive_session_id(path: Path) -> str:
    if path.parent.name == "logs":
        if path.parent.parent.name == ".system_generated":
            return path.parent.parent.parent.name
        return path.parent.parent.name
    return path.stem


def _extract_cwd_from_text(text: str) -> str | None:
    m = _CWD_LINE_RE.search(text)
    if not m:
        return None
    cand = m.group(1).strip()
    return cand or None


def _clean_antigravity_user_text(raw: str) -> str:
    m = _USER_REQ_RE.search(raw)
    if m:
        return m.group(1).strip()
    cleaned = raw
    for pat in _BOILERPLATE_BLOCKS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = _OUTER_USER_TAGS_RE.sub(" ", cleaned)
    # Drop T3 boilerplate tail when <t3_code_instructions> itself was truncated before closing tag
    if "<t3_code_instructions>" in cleaned.lower():
        return ""
    cleaned = re.sub(r"Use `t3_feedback` only when the user asks you to send T3 feedback\.", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _load_full_step_content(transcript_path: Path, step_index: int) -> str | None:
    full_path = transcript_path.with_name("transcript_full.jsonl")
    if not full_path.exists():
        return None
    try:
        with full_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if f'"step_index": {step_index}' not in line and f'"step_index":{step_index}' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict) and ev.get("step_index") == step_index:
                    val = ev.get("content")
                    return str(val) if isinstance(val, str) else None
    except OSError:
        return None
    return None


def _scan_initial_cwd(path: Path, max_lines: int = 8) -> str | None:
    """Recover session working directory from early USER_INPUT steps when resuming mid-file."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= max_lines:
                    break
                if "Your working directory:" not in line and '"cwd"' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if ev.get("cwd"):
                    return str(ev["cwd"])
                c = ev.get("content")
                if isinstance(c, str):
                    found = _extract_cwd_from_text(c)
                    if found:
                        return found
    except OSError:
        return None
    return None


def ingest_t3_file(
    db: Database,
    path: Path,
    *,
    workspace_root: Path | None = None,
    max_events: int = MAX_EVENTS_PER_TICK,
) -> dict[str, int]:
    if is_memd_blocked_path(str(path)):
        return {"inserted": 0, "skipped_blocked": 1, "skipped_purged": 0, "skipped_dup": 0}

    source_key = f"t3:{path.resolve()}"
    byte_offset, _ = get_cursor(db, source_key)
    lines, new_offset, file_size = read_complete_lines_chunk(path, byte_offset)
    if not lines:
        if file_size < byte_offset:
            save_cursor(db, source_key, 0, file_size, None)
        return {"inserted": 0, "skipped_blocked": 0, "skipped_purged": 0, "skipped_dup": 0}

    sid = _derive_session_id(path)
    tainted = False
    ro = db.open_ro()
    try:
        trow = ro.execute(
            "SELECT 1 FROM events WHERE session_id = ? AND origin_role = 'assistant_tainted' LIMIT 1",
            (f"t3:{sid}",),
        ).fetchone()
        tainted = trow is not None
    finally:
        ro.close()

    session_cwd: str | None = _scan_initial_cwd(path) if byte_offset > 0 else None
    items: list[IngestItem] = []
    processed_offset = byte_offset

    for idx, (line_offset, raw_line) in enumerate(lines):
        if len(items) >= max_events:
            break
        processed_offset = line_offset + len(raw_line.encode("utf-8")) + 1
        try:
            ev: Any = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        ts = str(ev.get("created_at") or ev.get("timestamp") or ev.get("ts") or utc_now_iso())
        ev_type = str(ev.get("type") or "")
        ev_type_upper = ev_type.upper()

        # --- Antigravity nested step format ---
        if ev_type_upper in ("USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE", "CHECKPOINT"):
            step_id = str(ev.get("step_index") if ev.get("step_index") is not None else f"off{line_offset}_{idx}")
            if ev_type_upper in ("GENERIC", "SYSTEM_MESSAGE", "CHECKPOINT"):
                continue

            if ev_type_upper == "USER_INPUT":
                raw_content = str(ev.get("content") or "")
                found_cwd = _extract_cwd_from_text(raw_content)
                if found_cwd:
                    session_cwd = found_cwd
                txt = _clean_antigravity_user_text(raw_content)
                trunc_fields = ev.get("truncated_fields") or []
                if (not txt or _TRUNC_MARKER_RE.search(txt)) and "content" in trunc_fields and ev.get("step_index") is not None:
                    full_content = _load_full_step_content(path, int(ev["step_index"]))
                    if full_content:
                        found_cwd2 = _extract_cwd_from_text(full_content)
                        if found_cwd2:
                            session_cwd = found_cwd2
                        txt = _clean_antigravity_user_text(full_content)

                scope = resolve_ingest_scope(db, ev.get("cwd") or session_cwd, workspace_root=workspace_root)
                if scope is None or not txt or is_memd_echo(txt):
                    continue
                if looks_like_external_paste(txt):
                    trust, role = "external", "external_turn"
                else:
                    trust, role = "agent", "human_turn"
                items.append(
                    IngestItem(
                        ingest_key=f"t3:{sid}:s{step_id}:u",
                        ts=ts,
                        scope=scope,
                        client_id="ingest-t3",
                        session_id=f"t3:{sid}",
                        trust=trust,
                        kind="turn",
                        origin_role=role,
                        body=redact_turn(txt, db.redact_key, trust=trust),
                        source_uri=str(path),
                        source_offset=line_offset,
                    )
                )
                continue

            # PLANNER_RESPONSE: check tool_calls for external network taint, ingest visible reply content only
            tool_calls = ev.get("tool_calls") or []
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        tname = str(tc.get("name") or tc.get("tool") or "")
                        if tname and is_external_network_tool(tname):
                            tainted = True

            txt = str(ev.get("content") or "").strip()
            if not txt or is_memd_echo(txt):
                continue
            scope = resolve_ingest_scope(db, ev.get("cwd") or session_cwd, workspace_root=workspace_root)
            if scope is None:
                continue
            trust = "agent_tainted" if tainted else "agent"
            role = "assistant_tainted" if tainted else "assistant"
            items.append(
                IngestItem(
                    ingest_key=f"t3:{sid}:s{step_id}:a",
                    ts=ts,
                    scope=scope,
                    client_id="ingest-t3",
                    session_id=f"t3:{sid}",
                    trust=trust,
                    kind="turn",
                    origin_role=role,
                    body=redact_turn(txt, db.redact_key, trust=trust),
                    source_uri=str(path),
                    source_offset=line_offset,
                )
            )
            continue

        # --- Legacy flat JSONL format ---
        if ev.get("cwd"):
            session_cwd = str(ev["cwd"])
        scope = resolve_ingest_scope(db, ev.get("cwd") or session_cwd, workspace_root=workspace_root)
        if scope is None:
            continue

        role_raw = str(ev.get("role") or ev.get("type") or "").lower()
        tool_name = str(ev.get("tool") or ev.get("tool_name") or ev.get("name") or "")
        msg_id = str(ev.get("id") or ev.get("step") or f"off{line_offset}_{idx}")

        if role_raw in ("tool", "tool_result", "tool_output"):
            if is_external_network_tool(tool_name):
                tainted = True
            txt = str(ev.get("content") or ev.get("output") or "").strip()
            if not txt or is_memd_echo(txt, tool_name=tool_name):
                continue
            items.append(
                IngestItem(
                    ingest_key=f"t3:{sid}:{msg_id}:tr",
                    ts=ts,
                    scope=scope,
                    client_id="ingest-t3",
                    session_id=f"t3:{sid}",
                    trust="external",
                    kind="tool",
                    origin_role="tool_result",
                    body=redact_and_truncate_tool(txt, db.redact_key),
                    source_uri=str(path),
                    source_offset=line_offset,
                )
            )
            continue

        if role_raw in ("tool_call", "tool_use"):
            if is_external_network_tool(tool_name):
                tainted = True
            continue

        if role_raw in ("user", "human"):
            txt = str(ev.get("content") or ev.get("text") or "").strip()
            if not txt or is_memd_echo(txt):
                continue
            if looks_like_external_paste(txt):
                trust, role = "external", "external_turn"
            else:
                trust, role = "agent", "human_turn"
            items.append(
                IngestItem(
                    ingest_key=f"t3:{sid}:{msg_id}:u",
                    ts=ts,
                    scope=scope,
                    client_id="ingest-t3",
                    session_id=f"t3:{sid}",
                    trust=trust,
                    kind="turn",
                    origin_role=role,
                    body=redact_turn(txt, db.redact_key, trust=trust),
                    source_uri=str(path),
                    source_offset=line_offset,
                )
            )
        elif role_raw in ("assistant", "model"):
            txt = str(ev.get("content") or ev.get("text") or "").strip()
            if not txt or is_memd_echo(txt):
                continue
            trust = "agent_tainted" if tainted else "agent"
            role = "assistant_tainted" if tainted else "assistant"
            items.append(
                IngestItem(
                    ingest_key=f"t3:{sid}:{msg_id}:a",
                    ts=ts,
                    scope=scope,
                    client_id="ingest-t3",
                    session_id=f"t3:{sid}",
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


def ingest_t3_dir(
    db: Database,
    t3_root: Path | None = None,
    *,
    workspace_root: Path | None = None,
    max_events: int = MAX_EVENTS_PER_TICK,
) -> dict[str, int]:
    root = t3_root or (Path.home() / ".t3" / "userdata")
    totals = {"files": 0, "inserted": 0, "skipped_purged": 0, "skipped_dup": 0, "skipped_blocked": 0}
    if not root.exists():
        return totals
    remaining = max_events
    for jf in sorted(root.rglob("transcript.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        if remaining <= 0:
            break
        res = ingest_t3_file(db, jf, workspace_root=workspace_root, max_events=remaining)
        totals["files"] += 1
        for k in ("inserted", "skipped_purged", "skipped_dup", "skipped_blocked"):
            totals[k] += int(res.get(k, 0))
        remaining -= int(res.get("inserted", 0))
    return totals
