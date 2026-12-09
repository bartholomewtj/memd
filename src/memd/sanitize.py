"""Secret scanning, keyed-HMAC redaction, vault path denylist, and external fence escaping."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from pathlib import Path

# Anchored secret detectors (run BEFORE any truncation)
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("anthropic", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("openai", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("github", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{30,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("google_api", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("url_creds", re.compile(r"://[^/\s:@]{1,64}:[^/\s@]{6,128}@")),
    ("kv_secret", re.compile(r"(?i)\b(?:api_?key|secret_?key|access_?token|auth_?token|bearer_?token|password|passwd)\s*[:=]\s*['\"]?([A-Za-z0-9_./+=-]{12,})['\"]?")),
]

# Blocked path patterns for private vaults and secret stores
BLOCKED_PATH_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)(?:^|[\\/])personal[\\/]vault[\\/](?:records|inbox)(?:[\\/]|$)"),
    re.compile(r"(?i)(?:^|[\\/])\.app-secrets(?:[\\/]|$)"),
    re.compile(r"(?i)(?:^|[\\/])\.tokens(?:[\\/]|$)"),
    re.compile(r"(?i)(?:^|[\\/])\.secrets(?:[\\/]|$)"),
    re.compile(r"(?i)(?:^|[\\/])example-ext[\\/]config\.js$"),
    re.compile(r"(?i)(?:^|[\\/])auth\.json$"),
    re.compile(r"(?i)(?:^|[\\/])\.env(?:\.[^\\/\s]+)?$"),
    re.compile(r"(?i)\.env$"),
    re.compile(r"(?i)\.(?:pem|key)$"),
    re.compile(r"(?i)(?:^|[\\/])[^\\/]*(?:credentials|secret)[^\\/]*$"),
]

# Allow committed example/template files
ALLOWED_TEMPLATE_RE = re.compile(r"(?i)\.(?:example|sample|template)$")

FENCE_OPEN = "«external»"
FENCE_CLOSE = "«/external»"
FENCE_OPEN_ESCAPED = "«\u200dexternal»"
FENCE_CLOSE_ESCAPED = "«/\u200dexternal»"


def ensure_redact_key(path: Path) -> bytes:
    if path.exists():
        data = path.read_bytes().strip()
        if len(data) >= 16:
            return data
    path.parent.mkdir(parents=True, exist_ok=True)
    key = os.urandom(32)
    path.write_bytes(key)
    return key


def is_blocked_path(path_str: str | None) -> bool:
    if not path_str:
        return False
    norm = path_str.strip()
    if ALLOWED_TEMPLATE_RE.search(norm):
        return False
    return any(p.search(norm) for p in BLOCKED_PATH_PATTERNS)


def detect_secrets(text: str) -> list[str]:
    found: list[str] = []
    for name, pat in SECRET_PATTERNS:
        if pat.search(text):
            found.append(name)
    return found


def redact_secrets(text: str, hmac_key: bytes) -> tuple[str, int]:
    count = 0

    def _sub(name: str, m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        raw = m.group(0).encode("utf-8", errors="replace")
        tag = hmac.new(hmac_key, raw, hashlib.sha256).hexdigest()[:8]
        return f"[REDACTED:{name}:{tag}]"

    out = text
    for name, pat in SECRET_PATTERNS:
        out = pat.sub(lambda m, n=name: _sub(n, m), out)
    return out, count


def escape_external_fence(text: str) -> str:
    return text.replace(FENCE_CLOSE, FENCE_CLOSE_ESCAPED).replace(FENCE_OPEN, FENCE_OPEN_ESCAPED)


def wrap_external_fence(text: str) -> str:
    return f"{FENCE_OPEN}{text}{FENCE_CLOSE}"


def check_explicit_write_safety(body: str, source_uri: str | None = None) -> str | None:
    """Return error reason if an explicit MCP write violates secret or vault rules, else None."""
    if is_blocked_path(source_uri):
        return f"SECRET_OR_VAULT_BLOCKED: blocked source_uri ({source_uri})"
    hits = detect_secrets(body)
    if hits:
        return f"SECRET_OR_VAULT_BLOCKED: detected secret pattern(s): {', '.join(hits)}"
    return None
