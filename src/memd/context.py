"""L0 mem_brief renderer, fact listing, public_repo isolation, and git-common-dir worktree scope resolution."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memd.auth import RANK_TO_TRUST, AuthPrincipal, is_tainted
from memd.db import Database
from memd.state import MemdError, resolve_scope_name

BRIEF_TOKEN_BUDGET = 500
KEY_SPLIT_RE = re.compile(r"[._-]+")
_GENERIC_KEY_TOKENS = frozenset(
    {
        "min", "max", "utc", "pct", "usd", "sec", "ms", "id", "eu", "us", "az",
        "url", "key", "val", "col", "dir", "env", "ver", "num", "cnt", "qty",
        "cap", "ttl", "sla", "ops", "api", "app", "cfg", "dev", "tmp", "log",
        "doc", "run", "set", "get", "new", "old", "all", "any", "top", "end",
        "avg", "sum", "day", "hrs", "days", "hours", "size", "flag", "mode",
        "path", "port", "host", "name", "type", "list", "info", "data", "base",
        "core", "prod", "tier", "rate", "time", "code", "rule", "spec", "note",
    }
)
_BULK_STEM_RE = re.compile(r"(?:(?<=^)|(?<=[._-]))\d+(?=$|[._-])")


def approx_tokens(obj: Any) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return max(1, (len(text) + 3) // 4)


def format_age(ts_iso: str, now_dt: datetime | None = None) -> str:
    now = now_dt or datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
    except ValueError:
        return "unknown"
    delta = max(0.0, (now - dt).total_seconds())
    if delta < 60:
        return f"{int(delta)}s"
    if delta < 3600:
        return f"{int(delta // 60)}m"
    if delta < 86400:
        return f"{int(delta // 3600)}h"
    return f"{int(delta // 86400)}d"


def _norm_path(p: Path) -> str:
    resolved = str(p.resolve())
    return resolved.lower() if os.name == "nt" else resolved


def resolve_cwd_scope(db: Database, cwd: str | Path) -> str | None:
    """Resolve cwd (including git worktrees via --git-common-dir) to a registered scope.

    Fail-closed (M7): if cwd is inside a git repo that does not match any registered scope's repo_root,
    returns None (never falls back to 'personal').
    """
    cwd_path = Path(cwd).resolve()
    is_git_repo = False
    canonical_repo_root: Path | None = None

    try:
        inside = subprocess.run(
            ["git", "-C", str(cwd_path), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if inside.returncode == 0 and inside.stdout.strip().lower() == "true":
            is_git_repo = True
            common = subprocess.run(
                ["git", "-C", str(cwd_path), "rev-parse", "--git-common-dir"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if common.returncode == 0 and common.stdout.strip():
                gdir = Path(common.stdout.strip())
                if not gdir.is_absolute():
                    gdir = (cwd_path / gdir).resolve()
                else:
                    gdir = gdir.resolve()
                canonical_repo_root = gdir.parent if gdir.name.lower() == ".git" else gdir
            else:
                top = subprocess.run(
                    ["git", "-C", str(cwd_path), "rev-parse", "--show-toplevel"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                if top.returncode == 0 and top.stdout.strip():
                    canonical_repo_root = Path(top.stdout.strip()).resolve()
    except (OSError, subprocess.SubprocessError):
        pass

    ro = db.open_ro()
    try:
        rows = ro.execute("SELECT scope, repo_root FROM scopes WHERE repo_root IS NOT NULL").fetchall()
    finally:
        ro.close()

    candidates: list[tuple[int, str]] = []
    target_norm = _norm_path(canonical_repo_root or cwd_path)

    for row in rows:
        root_str = row["repo_root"]
        if not root_str:
            continue
        root_norm = _norm_path(Path(root_str))
        if target_norm == root_norm or target_norm.startswith(root_norm + os.sep):
            candidates.append((len(root_norm), str(row["scope"])))

    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]

    # Unmapped git repo or unmapped directory: fail closed (return None, never fall back to personal)
    if is_git_repo:
        return None
    return None


def _get_scope_visibility(conn: sqlite3.Connection, scope: str) -> str | None:
    row = conn.execute("SELECT visibility FROM scopes WHERE scope = ?", (scope,)).fetchone()
    return str(row["visibility"]) if row is not None else None


def resolve_allowed_scopes(
    conn: sqlite3.Connection,
    principal: AuthPrincipal,
    requested: str | list[str] | None,
    *,
    include_global_for_private: bool = False,
    allow_all_when_none: bool = False,
) -> tuple[list[str], bool]:
    """Resolve effective scopes enforcing fail-closed public_repo isolation (M7).

    Returns (scope_names, public_repo_locked).
    """
    # Check if the principal itself is pinned to a public_repo default_scope
    client_default = None
    client_public_locked = False
    if principal.default_scope:
        client_default = resolve_scope_name(conn, principal.default_scope)
        if client_default and _get_scope_visibility(conn, client_default) == "public_repo":
            client_public_locked = True

    if requested is None:
        if client_public_locked and client_default:
            return [client_default], True
        if allow_all_when_none:
            rows = conn.execute("SELECT scope FROM scopes ORDER BY scope ASC").fetchall()
            return [str(r["scope"]) for r in rows], False
        if client_default:
            scopes = [client_default]
            if include_global_for_private and client_default != "global":
                if conn.execute("SELECT 1 FROM scopes WHERE scope = 'global'").fetchone():
                    scopes.append("global")
            return scopes, False
        return [], False

    req_list = [requested] if isinstance(requested, str) else list(requested)
    resolved: list[str] = []
    any_public = False

    for raw in req_list:
        name = resolve_scope_name(conn, raw)
        if name is None:
            raise MemdError("UNKNOWN_SCOPE", f"Unknown scope: {raw}")
        vis = _get_scope_visibility(conn, name)
        if client_public_locked and vis != "public_repo":
            # Fail-closed: a client pinned to a public_repo workspace cannot read private scopes!
            continue
        if vis == "public_repo":
            any_public = True
        if name not in resolved:
            resolved.append(name)

    if client_public_locked:
        # Strict isolation: if caller requested only private scopes (all filtered out), lock to [client_default]
        if not resolved and client_default:
            return [client_default], True
        return resolved, True

    if any_public:
        # If explicitly querying a public_repo scope (single), keep strictly to requested public_repo scope(s)
        if len(resolved) == 1:
            return resolved, True
        return resolved, False

    if include_global_for_private and len(resolved) == 1 and resolved[0] != "global":
        if conn.execute("SELECT 1 FROM scopes WHERE scope = 'global'").fetchone():
            resolved.append("global")
    return resolved, False


def find_newer_related_seqs(
    conn: sqlite3.Connection,
    scope: str,
    key: str,
    asserted_seq: int,
    limit: int = 3,
) -> list[int]:
    """Find newer curated notes/decisions/docs (NEVER turns/tools/bulk-clusters) genuinely about this fact key (M11)."""
    # Split namespace prefix vs leaf tokens so e.g. 'bcp.rpo_min' doesn't match every doc containing 'min' or 'ops'
    parts = key.split(".", 1)
    ns_tok = parts[0].lower() if len(parts) == 2 else ""
    leaf_raw = parts[1] if len(parts) == 2 else parts[0]
    leaf_tokens = [
        t.lower()
        for t in KEY_SPLIT_RE.split(leaf_raw)
        if len(t) >= 3 and t.lower() not in _GENERIC_KEY_TOKENS
    ]
    all_specific = [
        t.lower()
        for t in KEY_SPLIT_RE.split(key)
        if len(t) >= 3 and t.lower() not in _GENERIC_KEY_TOKENS
    ]

    # Build high-precision FTS5 expression: exact key OR AND-conjunction of >=2 specific tokens (never loose single-word OR!)
    clauses: list[str] = ['"' + key.replace('"', '""') + '"']
    if len(leaf_tokens) >= 2:
        clauses.append("(" + " AND ".join('"' + t.replace('"', '""') + '"' for t in leaf_tokens[:4]) + ")")
    elif len(leaf_tokens) == 1:
        if ns_tok and len(ns_tok) >= 3 and ns_tok not in _GENERIC_KEY_TOKENS:
            clauses.append(f'("{ns_tok}" AND "{leaf_tokens[0]}")')
        elif len(all_specific) >= 2:
            clauses.append("(" + " AND ".join('"' + t.replace('"', '""') + '"' for t in all_specific[:4]) + ")")
        elif len(leaf_tokens[0]) >= 6:
            clauses.append('"' + leaf_tokens[0].replace('"', '""') + '"')
    elif len(all_specific) >= 2:
        clauses.append("(" + " AND ".join('"' + t.replace('"', '""') + '"' for t in all_specific[:4]) + ")")

    fts_expr = " OR ".join(clauses)
    try:
        rows = conn.execute(
            """
            SELECT e.seq, e.subject
            FROM events_fts f
            JOIN events e ON e.seq = f.rowid
            LEFT JOIN event_supersessions s ON s.old_seq = e.seq
            WHERE events_fts MATCH ?
              AND e.scope = ?
              AND e.seq > ?
              AND e.redacted_at IS NULL
              AND e.trust IN ('agent', 'user')
              AND e.kind IN ('note', 'decision', 'doc')
              AND s.old_seq IS NULL
            ORDER BY e.seq DESC
            LIMIT 12
            """,
            (fts_expr, scope, asserted_seq),
        ).fetchall()
    except sqlite3.DatabaseError:
        return []
    if not rows:
        return []

    # Exclude bulk template clusters (subject stems with >=5 rows in this scope) so template noise never false-alarms L0 facts
    out: list[int] = []
    stem_cache: dict[str, int] = {}
    for r in rows:
        subj = r["subject"]
        if subj:
            stem = _BULK_STEM_RE.sub("#", str(subj).strip().lower())
            if "#" in stem:
                if stem not in stem_cache:
                    prefix = stem.split("#", 1)[0]
                    cnt = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM events WHERE scope = ? AND lower(subject) LIKE ? AND redacted_at IS NULL",
                            (scope, prefix + "%"),
                        ).fetchone()[0]
                    )
                    stem_cache[stem] = cnt
                if stem_cache[stem] >= 5:
                    continue
        out.append(int(r["seq"]))
        if len(out) >= limit:
            break
    return out


def _fact_priority_key(
    row: sqlite3.Row, shared_kv: set[tuple[str, str]] | None = None
) -> tuple[int, int, int, int, int, str, str]:
    # Deterministic ascending sort key: contested > pinned > higher trust > scope-unique > most recent > (scope, key)
    is_contested = 1 if row["status"] == "contested" else 0
    is_pinned = int(row["pinned"])
    trust_rank = int(row["trust_rank"])
    is_unique = 0 if (shared_kv and (str(row["key"]), str(row["value_json"])) in shared_kv) else 1
    return (
        -is_contested,
        -is_pinned,
        -trust_rank,
        -is_unique,
        -int(row["asserted_seq"]),
        str(row["scope"]),
        str(row["key"]),
    )


def render_brief(
    db: Database,
    principal: AuthPrincipal,
    *,
    scope: str | None = None,
    include_proposals: bool = True,
    budget_tokens: int = BRIEF_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Render <= 500-token L0 state brief for resolved scopes."""
    tainted = is_tainted(db, principal)
    ro = db.open_ro()
    try:
        scopes, public_repo_locked = resolve_allowed_scopes(
            ro,
            principal,
            scope,
            include_global_for_private=True,
            allow_all_when_none=False,
        )
        if not scopes:
            return {
                "scopes": [],
                "facts": [],
                "pending_proposals_count": 0,
                "session": {
                    "client_id": principal.client_id,
                    "trust_ceiling": principal.trust_ceiling,
                    "tainted": tainted,
                },
            }

        ph = ",".join("?" for _ in scopes)
        rows = ro.execute(
            f"""
            SELECT scope, key, value_json, asserted_seq, trust_rank, status, contender_seq, pinned, updated_ts
            FROM facts
            WHERE scope IN ({ph}) AND deleted_at_ts IS NULL
            """,
            scopes,
        ).fetchall()

        # Prioritize scope-unique facts ahead of standardized baselines cloned identically across >=2 private scopes.
        # Fail-closed: never consult cross-scope facts when public_repo_locked!
        shared_kv: set[tuple[str, str]] = set()
        if not public_repo_locked and len(rows) > 8:
            shared_kv = {
                (str(r["key"]), str(r["value_json"]))
                for r in ro.execute(
                    """
                    SELECT f.key, f.value_json
                    FROM facts f
                    JOIN scopes s ON s.scope = f.scope
                    WHERE s.visibility = 'private' AND f.deleted_at_ts IS NULL
                    GROUP BY f.key, f.value_json
                    HAVING COUNT(DISTINCT f.scope) >= 2
                    """
                ).fetchall()
            }

        rows_sorted = sorted(rows, key=lambda r: _fact_priority_key(r, shared_kv))

        pending_count = 0
        if include_proposals:
            pending_count = int(
                ro.execute(
                    f"SELECT COUNT(*) FROM fact_proposals WHERE scope IN ({ph}) AND status = 'pending'",
                    scopes,
                ).fetchone()[0]
            )

        base_shell = {
            "scopes": scopes,
            "facts": [],
            "total_facts": len(rows_sorted),
            "pending_proposals_count": pending_count,
            "session": {
                "client_id": principal.client_id,
                "trust_ceiling": principal.trust_ceiling,
                "tainted": tainted,
            },
        }
        used_tokens = approx_tokens(base_shell) + (12 if len(rows_sorted) > 8 else 0)
        facts_out: list[dict[str, Any]] = []
        included_count = 0

        for r in rows_sorted:
            newer = find_newer_related_seqs(ro, str(r["scope"]), str(r["key"]), int(r["asserted_seq"]))
            entry: dict[str, Any] = {
                "scope": str(r["scope"]),
                "key": str(r["key"]),
                "value": json.loads(r["value_json"]),
                "asserted_seq": int(r["asserted_seq"]),
                "trust": RANK_TO_TRUST[int(r["trust_rank"])],
                "date": str(r["updated_ts"])[:10],
            }
            if str(r["status"]) != "active":
                entry["status"] = str(r["status"])
            if bool(r["pinned"]):
                entry["pinned"] = True
            if newer:
                entry["newer_related_seqs"] = newer
            if r["contender_seq"] is not None:
                entry["contender_seq"] = int(r["contender_seq"])

            item_tok = approx_tokens(entry)
            if used_tokens + item_tok > budget_tokens and facts_out:
                break
            used_tokens += item_tok
            facts_out.append(entry)
            included_count += 1

        base_shell["facts"] = facts_out
        if included_count < len(rows_sorted):
            base_shell["omitted_facts_count"] = len(rows_sorted) - included_count
        return base_shell
    finally:
        ro.close()


def list_facts_and_proposals(
    db: Database,
    principal: AuthPrincipal,
    *,
    scope: str | None = None,
    prefix: str | None = None,
    include_contested: bool = True,
) -> dict[str, Any]:
    """Implementation of mem_facts tool."""
    now_dt = datetime.now(timezone.utc)
    ro = db.open_ro()
    try:
        scopes, _ = resolve_allowed_scopes(
            ro,
            principal,
            scope,
            include_global_for_private=False,
            allow_all_when_none=True,
        )
        if not scopes:
            return {"facts": [], "proposals": []}
        ph = ",".join("?" for _ in scopes)
        sql = f"""
            SELECT scope, key, value_json, asserted_seq, trust_rank, status, contender_seq, pinned, updated_ts
            FROM facts
            WHERE scope IN ({ph}) AND deleted_at_ts IS NULL
        """
        params: list[Any] = list(scopes)
        if not include_contested:
            sql += " AND status = 'active'"
        if prefix:
            sql += " AND key LIKE ?"
            params.append(f"{prefix}%")
        sql += " ORDER BY scope ASC, pinned DESC, trust_rank DESC, key ASC"

        facts = []
        for r in ro.execute(sql, params).fetchall():
            item: dict[str, Any] = {
                "scope": str(r["scope"]),
                "key": str(r["key"]),
                "value": json.loads(r["value_json"]),
                "asserted_seq": int(r["asserted_seq"]),
                "trust": RANK_TO_TRUST[int(r["trust_rank"])],
                "status": str(r["status"]),
                "pinned": bool(r["pinned"]),
                "age": format_age(str(r["updated_ts"]), now_dt),
                "updated_ts": str(r["updated_ts"]),
            }
            if r["contender_seq"] is not None:
                item["contender_seq"] = int(r["contender_seq"])
            facts.append(item)

        prop_sql = f"""
            SELECT assert_seq, scope, key, op, proposed_value_json, reason, proposed_by, status, created_ts
            FROM fact_proposals
            WHERE scope IN ({ph}) AND status = 'pending'
        """
        p_params: list[Any] = list(scopes)
        if prefix:
            prop_sql += " AND key LIKE ?"
            p_params.append(f"{prefix}%")
        prop_sql += " ORDER BY assert_seq DESC"

        proposals = []
        for p in ro.execute(prop_sql, p_params).fetchall():
            proposals.append(
                {
                    "proposal_seq": int(p["assert_seq"]),
                    "scope": str(p["scope"]),
                    "key": str(p["key"]),
                    "op": str(p["op"]),
                    "proposed_value": json.loads(p["proposed_value_json"]) if p["proposed_value_json"] is not None else None,
                    "reason": p["reason"],
                    "proposed_by": str(p["proposed_by"]),
                    "status": str(p["status"]),
                    "created_ts": str(p["created_ts"]),
                }
            )
        return {"facts": facts, "proposals": proposals}
    finally:
        ro.close()
