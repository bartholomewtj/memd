"""Read-only curated Markdown indexer (CONTEXT.md, STATE.md, DECISIONS.md) enforcing vault denylist and third-party fork trust downgrade."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from memd.db import Database, utc_now_iso
from memd.ingest.common import is_memd_blocked_path
from memd.sanitize import escape_external_fence, redact_secrets
from memd.state import MAX_BODY_CHARS, SPLIT_CHUNK_CHARS, apply_supersession_row

CURATED_FILENAMES = ("CONTEXT.md", "STATE.md", "DECISIONS.md", "PRACTICES.md")
VAULT_CATALOG_RE = re.compile(r"(?i)(?:^|[\\/])personal[\\/]vault[\\/]")
DEFAULT_THIRD_PARTY_SCOPES = frozenset({"vendor-fork"})


def _split_doc(body: str) -> list[str]:
    if len(body) <= MAX_BODY_CHARS:
        return [body]
    parts: list[str] = []
    rem = body
    while len(rem) > MAX_BODY_CHARS:
        cut = rem.rfind("\n", 0, SPLIT_CHUNK_CHARS)
        if cut < SPLIT_CHUNK_CHARS // 2:
            cut = SPLIT_CHUNK_CHARS
        parts.append(rem[:cut])
        rem = rem[cut:]
    if rem:
        parts.append(rem)
    return parts


def sync_markdown_file(
    db: Database,
    *,
    scope: str,
    file_path: Path,
    external_trust: bool = False,
    include_vault_catalog: bool = False,
) -> dict[str, Any]:
    """Index one curated Markdown file read-only as kind='doc', superseding prior version on change."""
    abs_str = str(file_path.resolve())
    if is_memd_blocked_path(abs_str):
        return {"status": "blocked", "path": abs_str}
    if not include_vault_catalog and VAULT_CATALOG_RE.search(abs_str):
        return {"status": "excluded_vault", "path": abs_str}
    if not file_path.exists() or not file_path.is_file():
        return {"status": "missing", "path": abs_str}

    st = os.stat(file_path)
    mtime_ms = int(st.st_mtime * 1000)
    raw = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return {"status": "empty", "path": abs_str}

    redacted, red_count = redact_secrets(raw, db.redact_key)
    trust = "external" if external_trust else "agent"
    body = escape_external_fence(redacted) if external_trust else redacted

    chunks = _split_doc(body)
    head_body = chunks[0]
    head_sha = hashlib.sha256(head_body.encode("utf-8")).digest()
    full_sha16 = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    subject = f"doc.{file_path.stem.lower()}"
    ingest_key = f"sync:{scope}:{file_path.name.lower()}:{full_sha16}"
    now = utc_now_iso()

    with db.write_tx() as conn:
        # Check purged_hashes anti-resurrection
        if (
            conn.execute(
                "SELECT 1 FROM purged_hashes WHERE body_sha256 = ? AND (source_uri = ? OR source_uri = '') LIMIT 1",
                (head_sha, abs_str),
            ).fetchone()
            is not None
        ):
            return {"status": "skipped_purged", "path": abs_str}

        # Find latest non-superseded doc event for this (scope, source_uri)
        prev = conn.execute(
            """
            SELECT e.seq, e.body_sha256, e.source_mtime_ms
            FROM events e
            LEFT JOIN event_supersessions s ON s.old_seq = e.seq
            WHERE e.scope = ? AND e.kind = 'doc' AND e.source_uri = ?
              AND e.parent_seq IS NULL AND e.redacted_at IS NULL
              AND s.old_seq IS NULL
            ORDER BY e.seq DESC LIMIT 1
            """,
            (scope, abs_str),
        ).fetchone()

        if prev is not None and bytes(prev["body_sha256"]) == head_sha:
            return {"status": "unchanged", "seq": int(prev["seq"]), "path": abs_str}

        supersedes_seq = int(prev["seq"]) if prev is not None else None
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO events(
                ts, scope, client_id, session_id, trust, kind, origin_role,
                subject, tags, source_uri, source_mtime_ms, ingest_key,
                parent_seq, supersedes_seq, body, body_sha256
            ) VALUES (?, ?, 'sync-files', ?, ?, 'doc', 'sync_doc', ?, 'curated_doc', ?, ?, ?, NULL, ?, ?, ?)
            """,
            (
                now,
                scope,
                f"sync:{scope}",
                trust,
                subject,
                abs_str,
                mtime_ms,
                ingest_key,
                supersedes_seq,
                head_body,
                head_sha,
            ),
        )
        if cur.rowcount == 0:
            return {"status": "unchanged", "path": abs_str}

        head_seq = int(cur.lastrowid)
        if supersedes_seq is not None:
            apply_supersession_row(conn, head_seq, supersedes_seq, now)

        for pidx, part in enumerate(chunks[1:], start=1):
            psha = hashlib.sha256(part.encode("utf-8")).digest()
            conn.execute(
                """
                INSERT OR IGNORE INTO events(
                    ts, scope, client_id, session_id, trust, kind, origin_role,
                    subject, tags, source_uri, source_mtime_ms, ingest_key,
                    parent_seq, supersedes_seq, body, body_sha256
                ) VALUES (?, ?, 'sync-files', ?, ?, 'doc', 'sync_doc', ?, 'curated_doc', ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    now,
                    scope,
                    f"sync:{scope}",
                    trust,
                    subject,
                    abs_str,
                    mtime_ms,
                    f"{ingest_key}:p{pidx}",
                    head_seq,
                    part,
                    psha,
                ),
            )

    return {
        "status": "updated" if supersedes_seq else "indexed",
        "seq": head_seq,
        "scope": scope,
        "trust": trust,
        "redactions": red_count,
        "path": abs_str,
    }


def sync_registered_scopes(
    db: Database,
    *,
    extra_roots: list[tuple[str, Path, bool]] | None = None,
    third_party_scopes: set[str] | frozenset[str] = DEFAULT_THIRD_PARTY_SCOPES,
    include_vault_catalog: bool = False,
) -> dict[str, Any]:
    """Sync CONTEXT.md / STATE.md / DECISIONS.md across all scopes with repo_root plus optional extra_roots."""
    ro = db.open_ro()
    try:
        rows = ro.execute("SELECT scope, repo_root, description FROM scopes WHERE repo_root IS NOT NULL").fetchall()
    finally:
        ro.close()

    targets: list[tuple[str, Path, bool]] = []
    for r in rows:
        sc = str(r["scope"])
        root = Path(str(r["repo_root"]))
        is_ext = (sc in third_party_scopes) or ("third-party" in str(r["description"]).lower())
        targets.append((sc, root, is_ext))
    if extra_roots:
        targets.extend(extra_roots)

    results: list[dict[str, Any]] = []
    counts = {"indexed": 0, "updated": 0, "unchanged": 0, "blocked": 0, "excluded_vault": 0}
    for scope, root, is_ext in targets:
        if not root.exists():
            continue
        for fname in CURATED_FILENAMES:
            fp = root / fname
            if fp.exists():
                res = sync_markdown_file(
                    db,
                    scope=scope,
                    file_path=fp,
                    external_trust=is_ext,
                    include_vault_catalog=include_vault_catalog,
                )
                results.append(res)
                st = res.get("status", "")
                if st in counts:
                    counts[st] += 1

    return {"counts": counts, "files": results}
