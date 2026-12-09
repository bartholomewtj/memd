"""Shared crash-safe transcript tailing primitives: size-based cursors, quick open-read-close, anti-echo, redact-before-truncate, anti-resurrection."""

from __future__ import annotations

import hashlib
import hmac
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memd.context import resolve_cwd_scope
from memd.db import Database, utc_now_iso
from memd.sanitize import escape_external_fence, is_blocked_path, redact_secrets
from memd.state import MAX_BODY_CHARS, SPLIT_CHUNK_CHARS

MAX_EVENTS_PER_TICK = 200
MAX_READ_BYTES_PER_TICK = 2 * 1024 * 1024  # 2 MB cap per file per tick
TOOL_TRUNCATE_LIMIT = 2048
TOOL_HEAD_BYTES = 1024
TOOL_TAIL_BYTES = 1024

MEMD_TOOL_RE = re.compile(r"(?i)(?:^|_|__)(?:mem_brief|mem_search|mem_read|mem_sql|mem_write|mem_facts)$")
MEMD_BRIEF_ECHO_RE = re.compile(r'"pending_proposals_count"\s*:\s*\d+[\s\S]{0,400}"trust_ceiling"')
MEMD_DB_PATH_RE = re.compile(r"(?i)(?:^|[\\/])appdata[\\/]local[\\/]memd(?:[\\/]|$)")
PASTE_OR_RELAY_RE = re.compile(
    r"(?i)(?:<t3_code_instructions>|<SYSTEM_MESSAGE>|<CONTEXT_SUMMARY>|-----BEGIN |^From:\s+\S+@|^Subject:\s+)"
)

# Tool names indicating network / external untrusted data -> taints subsequent assistant turns in that transcript (H4)
EXTERNAL_TOOL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?:web[_-]?(?:search|fetch)|(?:search|fetch)[_-]?web)"),
    re.compile(r"(?i)(?:gmail|email|calendar|drive|docs|sheets|slides|chat|slack|github|pr_|issue_)"),
    re.compile(r"(?i)(?:preview_|browser|chrome|curl|http|fetch|scrape|playwright)"),
    re.compile(r"(?i)^mcp_{1,2}(?!memd(?:_|__))"),
)


@dataclass
class IngestItem:
    ingest_key: str
    ts: str
    scope: str
    client_id: str
    session_id: str
    trust: str  # 'agent' | 'agent_tainted' | 'external' (NEVER 'user'!)
    kind: str   # 'turn' | 'tool'
    origin_role: str
    body: str
    source_uri: str
    source_offset: int
    subject: str | None = None
    tags: str = ""


def is_memd_blocked_path(path_str: str | None) -> bool:
    if not path_str:
        return False
    return is_blocked_path(path_str) or bool(MEMD_DB_PATH_RE.search(path_str))


def is_memd_echo(text: str, *, tool_name: str | None = None) -> bool:
    """Drop memd's own MCP calls, tool responses, and injected brief blocks (M11)."""
    if tool_name and MEMD_TOOL_RE.search(tool_name.strip()):
        return True
    if not text:
        return True
    if "<memd_brief>" in text or "memory://brief/" in text:
        return True
    if MEMD_BRIEF_ECHO_RE.search(text):
        return True
    if '"tainted_session"' in text and '"shadowed_superseded"' in text and '"channels_used"' in text:
        return True
    return False


def is_external_network_tool(tool_name: str | None) -> bool:
    if not tool_name:
        return False
    name = tool_name.strip()
    if MEMD_TOOL_RE.search(name):
        return False
    return any(p.search(name) for p in EXTERNAL_TOOL_PATTERNS)


def looks_like_external_paste(text: str) -> bool:
    if len(text) > 4000:
        return True
    return bool(PASTE_OR_RELAY_RE.search(text[:800]))


def redact_and_truncate_tool(text: str, hmac_key: bytes) -> str:
    """Redact secrets FIRST, then truncate to 2 KB (1 KB head + 1 KB tail + hmac8), then escape external fence (L6)."""
    redacted, _ = redact_secrets(text, hmac_key)
    if len(redacted) > TOOL_TRUNCATE_LIMIT:
        tag = hmac.new(hmac_key, redacted.encode("utf-8", errors="replace"), hashlib.sha256).hexdigest()[:8]
        redacted = (
            redacted[:TOOL_HEAD_BYTES]
            + f"\n...[truncated:{len(redacted)}chars:{tag}]...\n"
            + redacted[-TOOL_TAIL_BYTES:]
        )
    return escape_external_fence(redacted)


def redact_turn(text: str, hmac_key: bytes, *, trust: str) -> str:
    """Redact secrets before any split; fence-escape external turns."""
    redacted, _ = redact_secrets(text, hmac_key)
    if trust == "external":
        redacted = escape_external_fence(redacted)
    return redacted


def read_complete_lines_chunk(path: Path, byte_offset: int, *, max_bytes: int = MAX_READ_BYTES_PER_TICK) -> tuple[list[tuple[int, str]], int, int]:
    """Quick open-seek-read-close up to last complete '\\n' (Windows file-lock safe, L9).

    Detects file truncation/rotation by comparing current size against byte_offset.
    Returns ([(line_start_offset, line_text), ...], new_byte_offset, file_size).
    """
    st = path.stat()
    file_size = int(st.st_size)
    offset = 0 if file_size < byte_offset else byte_offset
    if offset >= file_size:
        return [], offset, file_size

    with path.open("rb") as fh:
        fh.seek(offset)
        raw = fh.read(min(max_bytes, file_size - offset))

    last_nl = raw.rfind(b"\n")
    if last_nl < 0:
        return [], offset, file_size

    complete = raw[: last_nl + 1]
    new_offset = offset + len(complete)
    lines: list[tuple[int, str]] = []
    pos = offset
    for chunk in complete.splitlines(keepends=True):
        text = chunk.decode("utf-8", errors="replace").strip()
        if text:
            lines.append((pos, text))
        pos += len(chunk)
    return lines, new_offset, file_size


def get_cursor(db: Database, source_key: str) -> tuple[int, int]:
    ro = db.open_ro()
    try:
        row = ro.execute(
            "SELECT byte_offset, file_size FROM ingest_cursors WHERE source_key = ?",
            (source_key,),
        ).fetchone()
        if row is None:
            return 0, 0
        return int(row["byte_offset"]), int(row["file_size"])
    finally:
        ro.close()


def save_cursor(db: Database, source_key: str, byte_offset: int, file_size: int, last_seq: int | None) -> None:
    now = utc_now_iso()
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO ingest_cursors(source_key, byte_offset, file_size, last_seq, updated_ts)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source_key) DO UPDATE SET
                byte_offset = excluded.byte_offset,
                file_size = excluded.file_size,
                last_seq = coalesce(excluded.last_seq, ingest_cursors.last_seq),
                updated_ts = excluded.updated_ts
            """,
            (source_key, byte_offset, file_size, last_seq, now),
        )


def resolve_ingest_scope(db: Database, cwd: str | None, *, workspace_root: Path | None = None) -> str | None:
    """Resolve transcript cwd to a registered scope; fail closed on unmapped git repos."""
    if not cwd:
        return "global"
    cwd_p = Path(cwd)
    if cwd_p.exists():
        sc = resolve_cwd_scope(db, cwd_p)
        if sc is not None:
            return sc
        if workspace_root is not None:
            try:
                if cwd_p.resolve() == workspace_root.resolve():
                    return "global"
            except OSError:
                pass
        # Check if inside a git repo — if unmapped git repo, skip (fail closed!)
        if (cwd_p / ".git").exists():
            return None
    return "global"


def _split_chunks(text: str) -> list[str]:
    if len(text) <= MAX_BODY_CHARS:
        return [text]
    parts: list[str] = []
    rem = text
    while len(rem) > MAX_BODY_CHARS:
        cut = rem.rfind("\n", 0, SPLIT_CHUNK_CHARS)
        if cut < SPLIT_CHUNK_CHARS // 2:
            cut = SPLIT_CHUNK_CHARS
        parts.append(rem[:cut])
        rem = rem[cut:]
    if rem:
        parts.append(rem)
    return parts


def insert_ingested_items(db: Database, items: list[IngestItem]) -> dict[str, int]:
    """Insert sanitized IngestItems enforcing non-laundering trust cap, purged_hashes anti-resurrection, and ingest_key idempotency."""
    inserted = 0
    skipped_purged = 0
    skipped_dup = 0
    skipped_blocked = 0
    last_seq: int | None = None

    with db.write_tx() as conn:
        valid_scopes = {str(r["scope"]) for r in conn.execute("SELECT scope FROM scopes").fetchall()}

        for item in items:
            # Non-negotiable H4 cap: transcript ingestion can NEVER mint rank-3 'user'!
            if item.trust not in ("agent", "agent_tainted", "external"):
                raise ValueError(f"Ingest trust violation: '{item.trust}' not allowed for passive ingestion")
            if is_memd_blocked_path(item.source_uri):
                skipped_blocked += 1
                continue
            if item.scope not in valid_scopes:
                skipped_blocked += 1
                continue

            chunks = _split_chunks(item.body)
            head_seq: int | None = None

            for part_idx, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue
                sha = hashlib.sha256(chunk.encode("utf-8")).digest()

                # M2 anti-resurrection check against purged_hashes
                purged = conn.execute(
                    "SELECT 1 FROM purged_hashes WHERE body_sha256 = ? AND (source_uri = ? OR source_uri = '') LIMIT 1",
                    (sha, item.source_uri),
                ).fetchone()
                if purged is not None:
                    skipped_purged += 1
                    break

                ikey = item.ingest_key if part_idx == 0 else f"{item.ingest_key}:p{part_idx}"
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO events(
                        ts, scope, client_id, session_id, trust, kind, origin_role,
                        subject, tags, source_uri, source_offset, ingest_key,
                        parent_seq, supersedes_seq, body, body_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        item.ts,
                        item.scope,
                        item.client_id,
                        item.session_id,
                        item.trust,
                        item.kind,
                        item.origin_role,
                        item.subject,
                        item.tags,
                        item.source_uri,
                        item.source_offset,
                        ikey,
                        head_seq if part_idx > 0 else None,
                        chunk,
                        sha,
                    ),
                )
                if cur.rowcount == 0:
                    skipped_dup += 1
                    if part_idx == 0:
                        existing = conn.execute("SELECT seq FROM events WHERE ingest_key = ?", (ikey,)).fetchone()
                        head_seq = int(existing["seq"]) if existing else None
                else:
                    seq = int(cur.lastrowid)
                    if part_idx == 0:
                        head_seq = seq
                    last_seq = seq
                    inserted += 1

    return {
        "inserted": inserted,
        "skipped_purged": skipped_purged,
        "skipped_dup": skipped_dup,
        "skipped_blocked": skipped_blocked,
        "last_seq": last_seq or 0,
    }
