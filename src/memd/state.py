"""Pure event-sourced L0 state fold, CAS assertions, supersessions, and secure redact/purge."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from memd.auth import TRUST_RANK, AuthPrincipal, compute_effective_trust
from memd.db import Database, utc_now_iso
from memd.sanitize import check_explicit_write_safety, escape_external_fence

SCOPE_RE = re.compile(r"^[a-z0-9_-]{2,36}$")
KEY_RE = re.compile(r"^[a-z0-9._-]{2,64}$")
ALLOWED_WRITE_KINDS = frozenset({"note", "decision", "episode", "doc"})
ALLOWED_SUPERSEDE_KINDS = frozenset({"note", "decision", "episode", "doc"})
ALLOWED_ASSERT_OPS = frozenset({"set", "unset", "add_item", "remove_item"})
MAX_BODY_CHARS = 16384
SPLIT_CHUNK_CHARS = 16000
MAX_VALUE_JSON_CHARS = 512
MAX_ASSERTIONS_PER_WRITE = 10


class _CasConflictAbort(Exception):
    def __init__(self, conflicts: list[dict[str, Any]]) -> None:
        self.conflicts = conflicts


class MemdError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"error": self.code, "message": self.message}
        if self.details:
            out.update(self.details)
        return out


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def _split_body(body: str) -> list[str]:
    if len(body) <= MAX_BODY_CHARS:
        return [body]
    parts: list[str] = []
    remaining = body
    while len(remaining) > MAX_BODY_CHARS:
        cut = remaining.rfind("\n", 0, SPLIT_CHUNK_CHARS)
        if cut < SPLIT_CHUNK_CHARS // 2:
            cut = SPLIT_CHUNK_CHARS
        parts.append(remaining[:cut])
        remaining = remaining[cut:]
    if remaining:
        parts.append(remaining)
    return parts


def _trigrams(s: str) -> set[str]:
    padded = f"  {s.lower()}  "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def find_similar_keys(conn: sqlite3.Connection, scope: str, key: str, limit: int = 3) -> list[str]:
    rows = conn.execute(
        "SELECT key FROM facts WHERE scope = ? AND deleted_at_ts IS NULL AND key <> ?",
        (scope, key),
    ).fetchall()
    if not rows:
        return []
    target = _trigrams(key)
    scored: list[tuple[float, str]] = []
    for row in rows:
        other = row["key"]
        other_tg = _trigrams(other)
        union = len(target | other_tg)
        if not union:
            continue
        jaccard = len(target & other_tg) / union
        if jaccard >= 0.45:
            scored.append((jaccard, other))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [k for _, k in scored[:limit]]


def _compute_next_value(
    cur_active_value_json: str | None,
    op: str,
    value: Any,
) -> tuple[str, bool]:
    """Return (next_value_json, is_deleted) for an assert operation."""
    if op == "set":
        val_json = canonical_json(value)
        if len(val_json) > MAX_VALUE_JSON_CHARS:
            raise MemdError("VALUE_TOO_LARGE", f"Assertion value JSON exceeds {MAX_VALUE_JSON_CHARS} chars")
        return val_json, False

    if op == "unset":
        return (cur_active_value_json if cur_active_value_json is not None else "null"), True

    if op in ("add_item", "remove_item"):
        if cur_active_value_json is None:
            cur_list: list[Any] = []
        else:
            parsed = json.loads(cur_active_value_json)
            if not isinstance(parsed, list):
                raise MemdError("TYPE_MISMATCH", f"op '{op}' requires existing fact value to be a JSON list")
            cur_list = list(parsed)

        target_canon = canonical_json(value)
        if op == "add_item":
            if not any(canonical_json(item) == target_canon for item in cur_list):
                cur_list.append(value)
        else:
            cur_list = [item for item in cur_list if canonical_json(item) != target_canon]

        val_json = canonical_json(cur_list)
        if len(val_json) > MAX_VALUE_JSON_CHARS:
            raise MemdError("VALUE_TOO_LARGE", f"Assertion value JSON exceeds {MAX_VALUE_JSON_CHARS} chars")
        return val_json, False

    raise MemdError("INVALID_OP", f"Unsupported assert op: {op}")


def apply_supersession_row(conn: sqlite3.Connection, seq: int, supersedes_seq: int | None, ts: str) -> None:
    """Pure fold step for event_supersessions (run on all events including redacted)."""
    if supersedes_seq is None:
        return
    conn.execute(
        """
        INSERT INTO event_supersessions(old_seq, latest_seq, direct_new_seq, updated_ts)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(old_seq) DO UPDATE SET
            latest_seq = excluded.latest_seq,
            direct_new_seq = excluded.direct_new_seq,
            updated_ts = excluded.updated_ts
        """,
        (supersedes_seq, seq, seq, ts),
    )
    conn.execute(
        "UPDATE event_supersessions SET latest_seq = ?, updated_ts = ? WHERE latest_seq = ?",
        (seq, ts, supersedes_seq),
    )


def _apply_fact_mutation(
    conn: sqlite3.Connection,
    *,
    seq: int,
    ts: str,
    scope: str,
    client_id: str,
    trust_rank: int,
    key: str,
    op: str,
    value: Any,
    reason: str | None,
) -> dict[str, Any]:
    """Deterministic single-assertion fold into facts, fact_history, and fact_proposals."""
    cur = conn.execute(
        "SELECT value_json, asserted_seq, trust_rank, status, contender_seq, pinned, deleted_at_ts "
        "FROM facts WHERE scope = ? AND key = ?",
        (scope, key),
    ).fetchone()
    is_active = cur is not None and cur["deleted_at_ts"] is None

    if is_active and trust_rank < int(cur["trust_rank"]):
        # Contested proposal against higher-trust (rank 3 user) fact
        proposed_val_json = None if op == "unset" else canonical_json(value)
        conn.execute(
            """
            UPDATE facts
            SET status = 'contested', contender_seq = ?, updated_ts = ?
            WHERE scope = ? AND key = ?
            """,
            (seq, ts, scope, key),
        )
        conn.execute(
            """
            INSERT INTO fact_proposals(
                assert_seq, scope, key, op, proposed_value_json, reason, proposed_by,
                status, created_ts, resolved_seq, resolved_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, NULL, NULL)
            """,
            (seq, scope, key, op, proposed_val_json, reason, client_id, ts),
        )
        return {"key": key, "status": "contested_proposal", "proposal_seq": seq}

    prev_val_json = cur["value_json"] if is_active else None
    next_val_json, is_deleted = _compute_next_value(prev_val_json, op, value)
    pinned = int(cur["pinned"]) if (is_active and not is_deleted) else 0
    deleted_ts = ts if is_deleted else None

    # Check if there are still any pending proposals on this key
    pending_row = conn.execute(
        "SELECT MAX(assert_seq) AS max_seq FROM fact_proposals WHERE scope = ? AND key = ? AND status = 'pending'",
        (scope, key),
    ).fetchone()
    pending_seq = pending_row["max_seq"] if (pending_row and pending_row["max_seq"] is not None and not is_deleted) else None
    new_status = "contested" if pending_seq is not None else "active"

    conn.execute(
        """
        INSERT INTO facts(
            scope, key, value_json, asserted_seq, trust_rank, status, contender_seq,
            pinned, deleted_at_ts, updated_ts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(scope, key) DO UPDATE SET
            value_json = excluded.value_json,
            asserted_seq = excluded.asserted_seq,
            trust_rank = excluded.trust_rank,
            status = excluded.status,
            contender_seq = excluded.contender_seq,
            pinned = excluded.pinned,
            deleted_at_ts = excluded.deleted_at_ts,
            updated_ts = excluded.updated_ts
        """,
        (scope, key, next_val_json, seq, trust_rank, new_status, pending_seq, pinned, deleted_ts, ts),
    )
    conn.execute(
        """
        INSERT INTO fact_history(
            assert_seq, scope, key, op, prev_value_json, new_value_json, trust_rank, client_id, ts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (seq, scope, key, op, prev_val_json, None if is_deleted else next_val_json, trust_rank, client_id, ts),
    )
    return {"key": key, "status": "applied", "asserted_seq": seq}


def apply_event_to_derived(conn: sqlite3.Connection, row: sqlite3.Row | dict[str, Any]) -> dict[str, Any] | None:
    """Pure event-sourced fold step: identical online and during full rebuild_derived (H1)."""
    seq = int(row["seq"])
    ts = str(row["ts"])
    scope = str(row["scope"])
    client_id = str(row["client_id"])
    trust = str(row["trust"])
    kind = str(row["kind"])
    body = str(row["body"])
    redacted_at = row["redacted_at"]
    supersedes_seq = row["supersedes_seq"]

    # Always fold supersession structural links (even if event was later redacted)
    if supersedes_seq is not None:
        apply_supersession_row(conn, seq, int(supersedes_seq), ts)

    if redacted_at is not None:
        return None

    trust_rank = TRUST_RANK[trust]

    if kind == "assert":
        if trust_rank < 2:
            return None
        payload = json.loads(body)
        return _apply_fact_mutation(
            conn,
            seq=seq,
            ts=ts,
            scope=scope,
            client_id=client_id,
            trust_rank=trust_rank,
            key=str(payload["key"]),
            op=str(payload["op"]),
            value=payload.get("value"),
            reason=payload.get("reason"),
        )

    if kind == "pin":
        if trust_rank < 3:
            return None
        payload = json.loads(body)
        key = str(payload["key"])
        pinned = 1 if payload.get("pinned") else 0
        cur = conn.execute(
            "SELECT value_json, deleted_at_ts FROM facts WHERE scope = ? AND key = ?",
            (scope, key),
        ).fetchone()
        if cur is None or cur["deleted_at_ts"] is not None:
            return None
        conn.execute(
            "UPDATE facts SET pinned = ?, updated_ts = ? WHERE scope = ? AND key = ?",
            (pinned, ts, scope, key),
        )
        conn.execute(
            """
            INSERT INTO fact_history(
                assert_seq, scope, key, op, prev_value_json, new_value_json, trust_rank, client_id, ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (seq, scope, key, "pin" if pinned else "unpin", cur["value_json"], cur["value_json"], 3, client_id, ts),
        )
        return {"key": key, "pinned": bool(pinned), "seq": seq}

    if kind == "resolve":
        if trust_rank < 3:
            return None
        payload = json.loads(body)
        proposal_seq = int(payload["proposal_seq"])
        verdict = str(payload["verdict"])
        if verdict not in ("approved", "rejected"):
            return None
        prop = conn.execute(
            "SELECT assert_seq, scope, key, op, proposed_value_json, reason, status "
            "FROM fact_proposals WHERE assert_seq = ?",
            (proposal_seq,),
        ).fetchone()
        if prop is None or prop["status"] != "pending":
            return None

        conn.execute(
            """
            UPDATE fact_proposals
            SET status = ?, resolved_seq = ?, resolved_ts = ?
            WHERE assert_seq = ?
            """,
            (verdict, seq, ts, proposal_seq),
        )
        p_scope = str(prop["scope"])
        p_key = str(prop["key"])
        if verdict == "approved":
            val = json.loads(prop["proposed_value_json"]) if prop["proposed_value_json"] is not None else None
            return _apply_fact_mutation(
                conn,
                seq=seq,
                ts=ts,
                scope=p_scope,
                client_id=client_id,
                trust_rank=3,
                key=p_key,
                op=str(prop["op"]),
                value=val,
                reason=payload.get("reason") or prop["reason"],
            )
        # Rejected: clear contested status if no other pending proposal remains
        other = conn.execute(
            "SELECT MAX(assert_seq) AS max_seq FROM fact_proposals WHERE scope = ? AND key = ? AND status = 'pending'",
            (p_scope, p_key),
        ).fetchone()
        next_contender = other["max_seq"] if (other and other["max_seq"] is not None) else None
        next_status = "contested" if next_contender is not None else "active"
        conn.execute(
            """
            UPDATE facts
            SET status = ?, contender_seq = ?, updated_ts = ?
            WHERE scope = ? AND key = ?
            """,
            (next_status, next_contender, ts, p_scope, p_key),
        )
        return {"proposal_seq": proposal_seq, "verdict": "rejected", "seq": seq}

    return None


def rebuild_derived(conn: sqlite3.Connection) -> dict[str, int]:
    """Deterministically reconstruct event_supersessions, facts, fact_history, fact_proposals from events."""
    conn.execute("DELETE FROM event_supersessions")
    conn.execute("DELETE FROM fact_proposals")
    conn.execute("DELETE FROM fact_history")
    conn.execute("DELETE FROM facts")

    rows = conn.execute(
        """
        SELECT seq, ts, scope, client_id, trust, kind, body, redacted_at, supersedes_seq
        FROM events
        ORDER BY seq ASC
        """
    ).fetchall()
    for row in rows:
        apply_event_to_derived(conn, row)

    return {
        "events_scanned": len(rows),
        "facts": conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
        "proposals": conn.execute("SELECT COUNT(*) FROM fact_proposals").fetchone()[0],
        "supersessions": conn.execute("SELECT COUNT(*) FROM event_supersessions").fetchone()[0],
    }


def resolve_scope_name(conn: sqlite3.Connection, requested: str) -> str | None:
    req = requested.strip().lower()
    row = conn.execute("SELECT scope FROM scopes WHERE scope = ?", (req,)).fetchone()
    if row is not None:
        return str(row["scope"])
    for srow in conn.execute("SELECT scope, aliases_json FROM scopes").fetchall():
        aliases = json.loads(srow["aliases_json"] or "[]")
        if req in [str(a).lower() for a in aliases]:
            return str(srow["scope"])
    return None


def _validate_write_request(
    principal: AuthPrincipal,
    *,
    body: str,
    kind: str,
    subject: str | None,
    source_uri: str | None,
    trust_downgrade: str | None,
    assertions: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Reject a malformed or unsafe mem_write before any DB work; return the assertion list."""
    if not principal.can_write:
        raise MemdError("FORBIDDEN", f"Client '{principal.client_id}' does not have write permission")
    if not isinstance(body, str) or not body.strip():
        raise MemdError("INVALID_BODY", "body must be a non-empty string")
    if kind not in ALLOWED_WRITE_KINDS:
        raise MemdError("INVALID_KIND", f"kind must be one of {sorted(ALLOWED_WRITE_KINDS)}")
    if subject is not None and not KEY_RE.match(subject):
        raise MemdError("INVALID_SUBJECT", "subject must match ^[a-z0-9._-]{2,64}$")
    if trust_downgrade is not None and trust_downgrade not in ("agent", "external", "agent_tainted"):
        raise MemdError("INVALID_TRUST", "trust_downgrade must be 'agent', 'agent_tainted', or 'external'")

    assertions = list(assertions or [])
    if len(assertions) > MAX_ASSERTIONS_PER_WRITE:
        raise MemdError("TOO_MANY_ASSERTIONS", f"At most {MAX_ASSERTIONS_PER_WRITE} assertions per write")

    safety_err = check_explicit_write_safety(body, source_uri)
    if safety_err:
        raise MemdError("SECRET_OR_VAULT_BLOCKED", safety_err)
    return assertions


def _resolve_or_create_write_scope(conn: sqlite3.Connection, req_scope: str, allow_new_scope: bool, now: str) -> str:
    """Resolve the write's scope by name/alias, creating it fail-closed as public_repo when allowed."""
    resolved_scope = resolve_scope_name(conn, req_scope)
    if resolved_scope is None:
        if not allow_new_scope:
            raise MemdError("UNKNOWN_SCOPE", f"Scope '{req_scope}' does not exist (pass allow_new_scope=true to create)")
        if not SCOPE_RE.match(req_scope):
            raise MemdError("INVALID_SCOPE", "scope must match ^[a-z0-9_-]{2,36}$")
        # Fail-closed visibility='public_repo' for agent-created scopes (M7)
        conn.execute(
            """
            INSERT INTO scopes(scope, description, visibility, repo_root, aliases_json, created_at)
            VALUES (?, ?, 'public_repo', NULL, '[]', ?)
            """,
            (req_scope, f"Agent-created scope {req_scope}", now),
        )
        resolved_scope = req_scope
    return resolved_scope


def _validate_supersede_target(
    conn: sqlite3.Connection, supersedes_seq: int, resolved_scope: str, effective_rank: int
) -> None:
    """Check supersedes_seq is a live chain head in the same scope that this writer's trust may replace (M6)."""
    target = conn.execute(
        "SELECT seq, scope, kind, trust, redacted_at FROM events WHERE seq = ?",
        (supersedes_seq,),
    ).fetchone()
    if target is None or target["redacted_at"] is not None:
        raise MemdError("SUPERSEDE_NOT_FOUND", f"Target seq {supersedes_seq} not found or redacted")
    if str(target["scope"]) != resolved_scope:
        raise MemdError("SUPERSEDE_SCOPE_MISMATCH", "supersedes_seq must be in the same scope")
    if str(target["kind"]) not in ALLOWED_SUPERSEDE_KINDS:
        raise MemdError("SUPERSEDE_INVALID_KIND", f"Cannot supersede event of kind '{target['kind']}'")
    if effective_rank < TRUST_RANK[str(target["trust"])]:
        raise MemdError("SUPERSEDE_TRUST_DENIED", "Cannot supersede a higher-trust event")
    existing_sup = conn.execute(
        "SELECT latest_seq FROM event_supersessions WHERE old_seq = ?",
        (supersedes_seq,),
    ).fetchone()
    if existing_sup is not None:
        raise MemdError(
            "not_chain_head",
            f"Event {supersedes_seq} is already superseded by {existing_sup['latest_seq']}",
            {"latest_seq": int(existing_sup["latest_seq"])},
        )


def _validate_assertions(
    conn: sqlite3.Connection,
    assertions: list[dict[str, Any]],
    *,
    resolved_scope: str,
    can_run_assertions: bool,
    effective_rank: int,
) -> list[dict[str, Any]]:
    """Validate every assertion up front (all-or-nothing CAS, M5); raise _CasConflictAbort on any CAS miss."""
    seen_keys: set[str] = set()
    cas_conflicts: list[dict[str, Any]] = []
    validated_asserts: list[dict[str, Any]] = []

    for item in assertions:
        key = str(item.get("key", "")).strip()
        op = str(item.get("op", "")).strip()
        if not KEY_RE.match(key):
            raise MemdError("INVALID_KEY", f"Assertion key '{key}' must match ^[a-z0-9._-]{{2,64}}$")
        if op not in ALLOWED_ASSERT_OPS:
            raise MemdError("INVALID_OP", f"Assertion op '{op}' must be one of {sorted(ALLOWED_ASSERT_OPS)}")
        if key in seen_keys:
            raise MemdError("DUPLICATE_ASSERT_KEY", f"Duplicate assertion key '{key}' in one write")
        seen_keys.add(key)

        val = item.get("value")
        if op in ("set", "add_item", "remove_item") and "value" not in item:
            raise MemdError("MISSING_VALUE", f"Assertion op '{op}' on key '{key}' requires 'value'")

        # Check secret safety on assertion value too
        if val is not None:
            val_str = canonical_json(val)
            val_err = check_explicit_write_safety(val_str)
            if val_err:
                raise MemdError("SECRET_OR_VAULT_BLOCKED", val_err)

        if can_run_assertions:
            cur = conn.execute(
                "SELECT value_json, asserted_seq, trust_rank, deleted_at_ts FROM facts WHERE scope = ? AND key = ?",
                (resolved_scope, key),
            ).fetchone()
            is_active = cur is not None and cur["deleted_at_ts"] is None
            actual_seq = int(cur["asserted_seq"]) if is_active else 0

            expected_seq = item.get("expected_seq")
            if expected_seq is not None and int(expected_seq) != actual_seq:
                cas_conflicts.append(
                    {
                        "key": key,
                        "expected_seq": int(expected_seq),
                        "actual_seq": actual_seq,
                        "current_value": json.loads(cur["value_json"]) if is_active else None,
                    }
                )
            else:
                # Dry-run value computation so type/size errors fail atomically before any insert
                if not (is_active and effective_rank < int(cur["trust_rank"])):
                    _compute_next_value(cur["value_json"] if is_active else None, op, val)
                elif op != "unset":
                    if len(canonical_json(val)) > MAX_VALUE_JSON_CHARS:
                        raise MemdError("VALUE_TOO_LARGE", f"Proposed value exceeds {MAX_VALUE_JSON_CHARS} chars")

        validated_asserts.append(
            {
                "key": key,
                "op": op,
                "value": val,
                "reason": item.get("reason"),
            }
        )

    if cas_conflicts:
        raise _CasConflictAbort(cas_conflicts)
    return validated_asserts


def _write_note_events(
    conn: sqlite3.Connection,
    principal: AuthPrincipal,
    *,
    stored_body: str,
    resolved_scope: str,
    kind: str,
    subject: str | None,
    tags_str: str,
    source_uri: str | None,
    supersedes_seq: int | None,
    effective_trust: str,
    now: str,
) -> tuple[int, bool, bool]:
    """Insert the note (head + continuation chunks) unless a 24h duplicate exists; return (seq, deduplicated, superseded_applied)."""
    # Fine-grained 24h dedupe (M5) — skip dedupe if applying a new supersession link
    chunks = _split_body(stored_body)
    head_body = chunks[0]
    head_sha = _sha256_text(head_body)
    deduplicated = False
    superseded_applied = False
    note_seq: int | None = None

    cutoff_dt = datetime.fromisoformat(now.replace("Z", "+00:00")) - timedelta(hours=24)
    cutoff_iso = cutoff_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    if len(chunks) == 1 and supersedes_seq is None:
        dup = conn.execute(
            """
            SELECT seq FROM events
            WHERE scope = ? AND kind = ? AND trust = ?
              AND coalesce(subject, '') = ? AND body_sha256 = ?
              AND redacted_at IS NULL AND ts >= ?
            ORDER BY seq DESC LIMIT 1
            """,
            (resolved_scope, kind, effective_trust, subject or "", head_sha, cutoff_iso),
        ).fetchone()
        if dup is not None:
            note_seq = int(dup["seq"])
            deduplicated = True

    if note_seq is None:
        cur = conn.execute(
            """
            INSERT INTO events(
                ts, scope, client_id, session_id, trust, kind, origin_role,
                subject, tags, source_uri, parent_seq, supersedes_seq, body, body_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, NULL, ?, ?, ?)
            """,
            (
                now,
                resolved_scope,
                principal.client_id,
                principal.session_id,
                effective_trust,
                kind,
                subject,
                tags_str,
                source_uri,
                supersedes_seq,
                head_body,
                head_sha,
            ),
        )
        note_seq = int(cur.lastrowid)
        if supersedes_seq is not None:
            apply_supersession_row(conn, note_seq, supersedes_seq, now)
            superseded_applied = True

        for part_body in chunks[1:]:
            conn.execute(
                """
                INSERT INTO events(
                    ts, scope, client_id, session_id, trust, kind, origin_role,
                    subject, tags, source_uri, parent_seq, supersedes_seq, body, body_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    now,
                    resolved_scope,
                    principal.client_id,
                    principal.session_id,
                    effective_trust,
                    kind,
                    subject,
                    tags_str,
                    source_uri,
                    note_seq,
                    part_body,
                    _sha256_text(part_body),
                ),
            )
    return note_seq, deduplicated, superseded_applied


def _emit_assertions(
    conn: sqlite3.Connection,
    principal: AuthPrincipal,
    validated_asserts: list[dict[str, Any]],
    *,
    can_run_assertions: bool,
    resolved_scope: str,
    effective_trust: str,
    note_seq: int,
    now: str,
) -> list[dict[str, Any]]:
    """Insert one assert event per validated assertion and fold it into facts; return per-key results."""
    assert_results: list[dict[str, Any]] = []
    for item in validated_asserts:
        if not can_run_assertions:
            assert_results.append(
                {
                    "key": item["key"],
                    "status": "refused",
                    "reason": "trust_too_low_or_tainted" if principal.can_assert else "client_cannot_assert",
                }
            )
            continue

        existed_before = (
            conn.execute(
                "SELECT 1 FROM facts WHERE scope = ? AND key = ? AND deleted_at_ts IS NULL",
                (resolved_scope, item["key"]),
            ).fetchone()
            is not None
        )
        similar = [] if existed_before else find_similar_keys(conn, resolved_scope, item["key"])

        payload_obj: dict[str, Any] = {"key": item["key"], "op": item["op"]}
        if item["op"] != "unset":
            payload_obj["value"] = item["value"]
        if item["reason"] is not None:
            payload_obj["reason"] = item["reason"]
        assert_body = canonical_json(payload_obj)
        assert_sha = _sha256_text(assert_body)

        acur = conn.execute(
            """
            INSERT INTO events(
                ts, scope, client_id, session_id, trust, kind, origin_role,
                subject, tags, source_uri, parent_seq, supersedes_seq, body, body_sha256
            ) VALUES (?, ?, ?, ?, ?, 'assert', NULL, ?, '', NULL, ?, NULL, ?, ?)
            """,
            (
                now,
                resolved_scope,
                principal.client_id,
                principal.session_id,
                effective_trust,
                item["key"],
                note_seq,
                assert_body,
                assert_sha,
            ),
        )
        aseq = int(acur.lastrowid)
        ev_row = {
            "seq": aseq,
            "ts": now,
            "scope": resolved_scope,
            "client_id": principal.client_id,
            "trust": effective_trust,
            "kind": "assert",
            "body": assert_body,
            "redacted_at": None,
            "supersedes_seq": None,
        }
        res = apply_event_to_derived(conn, ev_row) or {"key": item["key"], "status": "refused"}
        if similar:
            res["similar_keys"] = similar
        assert_results.append(res)
    return assert_results


def write_event_and_assertions(
    db: Database,
    principal: AuthPrincipal,
    *,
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
    assertions: list[dict[str, Any]] | None = None,
    ts_override: str | None = None,
) -> dict[str, Any]:
    """Atomic mem_write implementation with CAS rollback, supersession head validation, and 24h dedupe."""
    assertions = _validate_write_request(
        principal,
        body=body,
        kind=kind,
        subject=subject,
        source_uri=source_uri,
        trust_downgrade=trust_downgrade,
        assertions=assertions,
    )

    effective_trust = compute_effective_trust(
        db,
        principal,
        requested_downgrade=trust_downgrade,
        explicit_tainted=tainted,
    )
    effective_rank = TRUST_RANK[effective_trust]

    stored_body = escape_external_fence(body) if effective_trust == "external" else body
    tags_str = " ".join(t.strip() for t in (tags or []) if t and t.strip())
    now = ts_override or utc_now_iso()

    req_scope = (scope or principal.default_scope or "").strip().lower()
    if not req_scope:
        raise MemdError("SCOPE_REQUIRED", "scope is required when client has no default_scope")

    can_run_assertions = principal.can_assert and effective_rank >= 2

    try:
        with db.write_tx() as conn:
            resolved_scope = _resolve_or_create_write_scope(conn, req_scope, allow_new_scope, now)

            # 1. Validate supersedes_seq (M6: chain-head-only, same scope, trust >= target)
            if supersedes_seq is not None:
                _validate_supersede_target(conn, supersedes_seq, resolved_scope, effective_rank)

            # 2. Validate ALL assertions up front for all-or-nothing CAS rollback (M5)
            validated_asserts = _validate_assertions(
                conn,
                assertions,
                resolved_scope=resolved_scope,
                can_run_assertions=can_run_assertions,
                effective_rank=effective_rank,
            )

            # 3. Insert the note (or reuse a 24h duplicate)
            note_seq, deduplicated, superseded_applied = _write_note_events(
                conn,
                principal,
                stored_body=stored_body,
                resolved_scope=resolved_scope,
                kind=kind,
                subject=subject,
                tags_str=tags_str,
                source_uri=source_uri,
                supersedes_seq=supersedes_seq,
                effective_trust=effective_trust,
                now=now,
            )

            # 4. Emit assert events & fold
            assert_results = _emit_assertions(
                conn,
                principal,
                validated_asserts,
                can_run_assertions=can_run_assertions,
                resolved_scope=resolved_scope,
                effective_trust=effective_trust,
                note_seq=note_seq,
                now=now,
            )
    except _CasConflictAbort as abort:
        return {"error": "cas_conflict", "conflicts": abort.conflicts}

    return {
        "seq": note_seq,
        "scope": resolved_scope,
        "trust": effective_trust,
        "deduplicated": deduplicated,
        "superseded_applied": superseded_applied,
        "assertions": assert_results,
    }


def pin_fact(
    db: Database,
    scope: str,
    key: str,
    pinned: bool,
    *,
    session_id: str = "cli:admin",
    ts_override: str | None = None,
) -> dict[str, Any]:
    """Rank-3 owner action: pin or unpin an existing active fact."""
    now = ts_override or utc_now_iso()
    with db.write_tx() as conn:
        resolved = resolve_scope_name(conn, scope)
        if resolved is None:
            raise MemdError("UNKNOWN_SCOPE", f"Scope '{scope}' not found")
        cur = conn.execute(
            "SELECT 1 FROM facts WHERE scope = ? AND key = ? AND deleted_at_ts IS NULL",
            (resolved, key),
        ).fetchone()
        if cur is None:
            raise MemdError("FACT_NOT_FOUND", f"Active fact {resolved}/{key} not found")
        body = canonical_json({"key": key, "pinned": 1 if pinned else 0})
        c = conn.execute(
            """
            INSERT INTO events(
                ts, scope, client_id, session_id, trust, kind, subject, tags, body, body_sha256
            ) VALUES (?, ?, 'cli-admin', ?, 'user', 'pin', ?, '', ?, ?)
            """,
            (now, resolved, session_id, key, body, _sha256_text(body)),
        )
        seq = int(c.lastrowid)
        ev = {
            "seq": seq,
            "ts": now,
            "scope": resolved,
            "client_id": "cli-admin",
            "trust": "user",
            "kind": "pin",
            "body": body,
            "redacted_at": None,
            "supersedes_seq": None,
        }
        res = apply_event_to_derived(conn, ev)
    return res or {"key": key, "pinned": pinned, "seq": seq}


def resolve_proposal(
    db: Database,
    proposal_seq: int,
    verdict: str,
    *,
    reason: str | None = None,
    session_id: str = "cli:admin",
    ts_override: str | None = None,
) -> dict[str, Any]:
    """Rank-3 owner action: approve or reject a pending fact_proposal."""
    if verdict not in ("approved", "rejected"):
        raise MemdError("INVALID_VERDICT", "verdict must be 'approved' or 'rejected'")
    now = ts_override or utc_now_iso()
    with db.write_tx() as conn:
        prop = conn.execute(
            "SELECT assert_seq, scope, key, status FROM fact_proposals WHERE assert_seq = ?",
            (proposal_seq,),
        ).fetchone()
        if prop is None:
            raise MemdError("PROPOSAL_NOT_FOUND", f"Proposal {proposal_seq} not found")
        if prop["status"] != "pending":
            raise MemdError("PROPOSAL_NOT_PENDING", f"Proposal {proposal_seq} is already {prop['status']}")
        payload: dict[str, Any] = {"proposal_seq": proposal_seq, "verdict": verdict}
        if reason:
            payload["reason"] = reason
        body = canonical_json(payload)
        c = conn.execute(
            """
            INSERT INTO events(
                ts, scope, client_id, session_id, trust, kind, subject, tags, body, body_sha256
            ) VALUES (?, ?, 'cli-admin', ?, 'user', 'resolve', ?, '', ?, ?)
            """,
            (now, str(prop["scope"]), session_id, str(prop["key"]), body, _sha256_text(body)),
        )
        seq = int(c.lastrowid)
        ev = {
            "seq": seq,
            "ts": now,
            "scope": str(prop["scope"]),
            "client_id": "cli-admin",
            "trust": "user",
            "kind": "resolve",
            "body": body,
            "redacted_at": None,
            "supersedes_seq": None,
        }
        res = apply_event_to_derived(conn, ev)
    return {"resolved_seq": seq, "proposal_seq": proposal_seq, "verdict": verdict, "result": res}


def redact_event(db: Database, seq: int, reason: str) -> dict[str, Any]:
    """Single-statement secure redaction + FTS5 secure-delete + full derived rebuild + WAL truncate (M2)."""
    now = utc_now_iso()
    with db.write_tx() as conn:
        row = conn.execute("SELECT seq, redacted_at FROM events WHERE seq = ?", (seq,)).fetchone()
        if row is None:
            raise MemdError("NOT_FOUND", f"Event {seq} not found")
        if row["redacted_at"] is not None:
            return {"seq": seq, "already_redacted": True}

        conn.execute("UPDATE meta SET v = '1' WHERE k = 'purge_mode'")
        try:
            conn.execute(
                "UPDATE events SET body = '[REDACTED]', redacted_at = ?, redacted_reason = ? WHERE seq = ?",
                (now, reason, seq),
            )
            conn.execute("DELETE FROM event_vectors WHERE seq = ?", (seq,))
            stats = rebuild_derived(conn)
        finally:
            conn.execute("UPDATE meta SET v = '0' WHERE k = 'purge_mode'")
    db.checkpoint_truncate()
    return {"seq": seq, "redacted_at": now, "reason": reason, "rebuild": stats}


def purge_events(db: Database, seqs: list[int]) -> dict[str, Any]:
    """Hard purge with transitive parent_seq FK closure, purged_hashes tombstones, and WAL truncate (M1, M2)."""
    if not seqs:
        return {"purged_seqs": [], "purged_count": 0}
    now = utc_now_iso()
    with db.write_tx() as conn:
        placeholders = ",".join("?" for _ in seqs)
        closed_rows = conn.execute(
            f"""
            WITH RECURSIVE closed(seq) AS (
                SELECT seq FROM events WHERE seq IN ({placeholders})
                UNION
                SELECT e.seq FROM events e JOIN closed c ON e.parent_seq = c.seq
            )
            SELECT seq, source_uri, body_sha256 FROM events WHERE seq IN (SELECT seq FROM closed)
            ORDER BY seq ASC
            """,
            seqs,
        ).fetchall()
        if not closed_rows:
            return {"purged_seqs": [], "purged_count": 0}

        closed_seqs = [int(r["seq"]) for r in closed_rows]
        for r in closed_rows:
            conn.execute(
                """
                INSERT OR IGNORE INTO purged_hashes(source_uri, body_sha256, purged_ts)
                VALUES (?, ?, ?)
                """,
                (r["source_uri"] or "", r["body_sha256"], now),
            )

        conn.execute("UPDATE meta SET v = '1' WHERE k = 'purge_mode'")
        try:
            # Clear derived tables first so FKs referencing events(seq) never block deletion
            conn.execute("DELETE FROM event_supersessions")
            conn.execute("DELETE FROM fact_proposals")
            conn.execute("DELETE FROM fact_history")
            conn.execute("DELETE FROM facts")

            del_placeholders = ",".join("?" for _ in closed_seqs)
            conn.execute(f"DELETE FROM event_vectors WHERE seq IN ({del_placeholders})", closed_seqs)
            conn.execute(f"DELETE FROM events WHERE seq IN ({del_placeholders})", closed_seqs)

            stats = rebuild_derived(conn)

            # Append retract audit event (count + timestamp only, zero content)
            audit_body = canonical_json({"purged_count": len(closed_seqs), "ts": now})
            conn.execute(
                """
                INSERT INTO events(
                    ts, scope, client_id, session_id, trust, kind, subject, tags, body, body_sha256
                ) VALUES (?, 'global', 'cli-admin', 'cli:purge', 'user', 'retract', NULL, '', ?, ?)
                """,
                (now, audit_body, _sha256_text(audit_body)),
            )
        finally:
            conn.execute("UPDATE meta SET v = '0' WHERE k = 'purge_mode'")

    db.checkpoint_truncate()
    return {"purged_seqs": closed_seqs, "purged_count": len(closed_seqs), "rebuild": stats}
