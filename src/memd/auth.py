"""Bearer authentication, trust lattice enforcement, one-time nonces, and restart-safe taint latches."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from memd.db import Database, utc_now_iso

TRUST_RANK: dict[str, int] = {
    "external": 0,
    "agent_tainted": 1,
    "agent": 2,
    "user": 3,
}
RANK_TO_TRUST: dict[int, str] = {v: k for k, v in TRUST_RANK.items()}

CLIENT_FALLBACK_TTL_MINUTES = 30


@dataclass(frozen=True)
class AuthPrincipal:
    client_id: str
    trust_ceiling: str  # 'external' | 'agent' | 'user' (user only for admin/nonce path)
    default_scope: str | None
    can_write: bool
    can_assert: bool
    conversation_id: str | None
    is_admin: bool = False

    @property
    def session_id(self) -> str:
        return f"conv:{self.conversation_id}" if self.conversation_id else f"client:{self.client_id}"

    @property
    def latch_key(self) -> str:
        return self.session_id


def sha256_bytes(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def authenticate_mcp_bearer(
    db: Database,
    bearer_token: str | None,
    conversation_id: str | None = None,
) -> AuthPrincipal | None:
    """Authenticate an MCP HTTP caller. Strictly rejects 'system_admin' / rank-3 tokens (H5)."""
    if not bearer_token:
        return None
    digest = sha256_bytes(bearer_token.strip())
    ro = db.open_ro()
    try:
        rows = ro.execute(
            """
            SELECT id, token_hash, trust_ceiling, default_scope, can_write, can_assert
            FROM clients
            WHERE token_hash IS NOT NULL
              AND revoked_at IS NULL
              AND trust_ceiling IN ('external', 'agent')
            """
        ).fetchall()
    finally:
        ro.close()

    for row in rows:
        if hmac.compare_digest(bytes(row["token_hash"]), digest):
            conv = conversation_id.strip() if conversation_id and conversation_id.strip() else None
            return AuthPrincipal(
                client_id=row["id"],
                trust_ceiling=row["trust_ceiling"],
                default_scope=row["default_scope"],
                can_write=bool(row["can_write"]),
                can_assert=bool(row["can_assert"]),
                conversation_id=conv,
                is_admin=False,
            )
    return None


def authenticate_admin_token(db: Database, bearer_token: str | None) -> AuthPrincipal | None:
    """Authenticate owner CLI / admin-ui confirmed-button admin calls via .secrets/memd-admin.token."""
    if not bearer_token or not db.config.admin_token_path.exists():
        return None
    expected = db.config.admin_token_path.read_text(encoding="utf-8").strip()
    if not expected or not hmac.compare_digest(bearer_token.strip(), expected):
        return None
    return AuthPrincipal(
        client_id="cli-admin",
        trust_ceiling="user",
        default_scope="personal",
        can_write=True,
        can_assert=True,
        conversation_id=None,
        is_admin=True,
    )


def is_tainted_conn(ro: sqlite3.Connection, principal: AuthPrincipal) -> bool:
    """Check persistent taint latch on an already-open read-only connection (H2)."""
    if principal.is_admin:
        return False
    now = utc_now_iso()
    keys = [principal.latch_key]
    if principal.conversation_id is not None:
        # Also honor a client-level fallback latch if set
        keys.append(f"client:{principal.client_id}")
    placeholders = ",".join("?" for _ in keys)
    row = ro.execute(
        f"""
        SELECT latch_key FROM taint_latches
        WHERE latch_key IN ({placeholders})
          AND (expires_ts IS NULL OR expires_ts > ?)
        LIMIT 1
        """,
        (*keys, now),
    ).fetchone()
    return row is not None


def is_tainted(db: Database, principal: AuthPrincipal) -> bool:
    """Check persistent taint latch (conversation-scoped or fail-closed client TTL) (H2)."""
    if principal.is_admin:
        return False
    ro = db.open_ro()
    try:
        return is_tainted_conn(ro, principal)
    finally:
        ro.close()


def latch_taint(db: Database, principal: AuthPrincipal, external_seq: int) -> None:
    """Persist taint latch BEFORE sending response containing untrusted content (H2, H3)."""
    if principal.is_admin:
        return
    now_dt = datetime.now(timezone.utc)
    now = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    expires = (
        None
        if principal.conversation_id is not None
        else (now_dt + timedelta(minutes=CLIENT_FALLBACK_TTL_MINUTES)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    )
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO taint_latches(latch_key, first_external_seq, latched_ts, expires_ts)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(latch_key) DO UPDATE SET
                latched_ts = excluded.latched_ts,
                expires_ts = CASE
                    WHEN taint_latches.expires_ts IS NULL THEN NULL
                    ELSE excluded.expires_ts
                END
            """,
            (principal.latch_key, external_seq, now, expires),
        )


def compute_effective_trust(
    db: Database,
    principal: AuthPrincipal,
    *,
    requested_downgrade: str | None = None,
    explicit_tainted: bool = False,
) -> str:
    """Monotonic trust computation — never elevates above client ceiling or taint cap."""
    rank = TRUST_RANK[principal.trust_ceiling]
    if not principal.is_admin:
        if explicit_tainted or is_tainted(db, principal):
            rank = min(rank, TRUST_RANK["agent_tainted"])
    if requested_downgrade is not None:
        if requested_downgrade not in TRUST_RANK:
            raise ValueError(f"Unknown trust downgrade: {requested_downgrade}")
        rank = min(rank, TRUST_RANK[requested_downgrade])
    return RANK_TO_TRUST[rank]


def issue_nonce(db: Database, action: str, target_ref: str, *, ttl_seconds: int = 120) -> str:
    """Issue a one-time confirmation nonce for rank-3 human actions (H5)."""
    raw = secrets.token_urlsafe(24)
    expires = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO auth_nonces(nonce_hash, action, target_ref, expires_ts, used_ts) VALUES (?, ?, ?, ?, NULL)",
            (sha256_bytes(raw), action, target_ref, expires),
        )
    return raw


def redeem_nonce(db: Database, nonce: str, action: str, target_ref: str) -> bool:
    """Consume a one-time confirmation nonce atomically."""
    now = utc_now_iso()
    digest = sha256_bytes(nonce.strip())
    with db.write_tx() as conn:
        row = conn.execute(
            """
            SELECT nonce_hash FROM auth_nonces
            WHERE nonce_hash = ? AND action = ? AND target_ref = ?
              AND used_ts IS NULL AND expires_ts > ?
            """,
            (digest, action, target_ref, now),
        ).fetchone()
        if row is None:
            return False
        conn.execute("UPDATE auth_nonces SET used_ts = ? WHERE nonce_hash = ?", (now, digest))
        return True
