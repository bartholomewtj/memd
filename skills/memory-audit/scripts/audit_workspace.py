#!/usr/bin/env python3
"""Zero-dependency read-only workspace memory auditor for AI coding tools.

Evaluates a repository or multi-repo workspace against empirical findings from a 2,244-run
agent memory study, using plain-English labels and defined terms. Runs standalone with
Python 3.10+ standard library only (zero third-party or memd imports), or via `mem audit`.
Strictly read-only: never modifies files and never reads or echoes secrets.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.1"

# Empirical thresholds from 2,244 live coding-agent runs across Claude and Gemini models
CROSSOVER_LOW_BYTES = 15 * 1024       # ~15 KB: simple Markdown beats memory servers below this
CROSSOVER_HIGH_BYTES = 50 * 1024      # ~50 KB: local search index strongly pays off above this
ALWAYS_LOADED_LINE_WARN = 200         # Keep always-loaded instruction files under ~200 lines
ALWAYS_LOADED_LINE_CRIT = 400
CHUNK_TRIGGER_CHARS = 1050            # Long documents need ## headings so search splits cleanly
LONG_SECTION_CHARS = 3500             # Continuous wall of text without a ## heading
ARCHIVE_FILE_COUNT_INDEX = 10         # >=10 separate memory docs favors a searchable index

# Plain-English definitions rendered directly in every report
GLOSSARY: tuple[tuple[str, str], ...] = (
    (
        "Always-Loaded Instructions",
        "Files your AI coding tool reads automatically on every turn (such as CLAUDE.md, AGENTS.md, MEMORY.md, CONTEXT.md, or .cursorrules). Every extra kilobyte here is re-sent and billed repeatedly.",
    ),
    (
        "Current Facts (STATE.md)",
        "One short file (~500 tokens max) holding live operational settings that change over time (deploy targets, ports, active rules) so agents don't have to hunt through old notes.",
    ),
    (
        "Reference Archive",
        "Long design docs, past decisions, and history stored outside always-loaded files and read only when needed.",
    ),
    (
        "15 KB Crossover",
        "The empirical tipping point found in our 2,244-run study: below ~15 KB of notes, plain Markdown is faster and cheaper than adding a memory server; above ~50 KB or across multiple repos, a local search index wins.",
    ),
    (
        "Prompt-Cache Write Cost",
        "When new context or large tool outputs enter a conversation, some providers (notably Claude at 2x input price for 1-hour cache) charge extra to cache them, making bloated files and wide database queries expensive.",
    ),
    (
        "Local Search Index (Hybrid Search)",
        "A lightweight local database combining keyword search and meaning-based (vector) search over heading-sized chunks—fast, private, and requiring no extra cloud LLM calls.",
    ),
)

SKIP_DIRS = frozenset({
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".nuxt",
    ".svelte-kit",
    "target",
    "vendor",
    "coverage",
    ".tox",
    ".eggs",
    ".turbo",
    ".cache",
    ".memory-audit-backup",
})

# Safety Invariant #1: strict secret & personal vault exclusion (never walk into or read)
BLOCKED_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?:^|[\\/])\.env(?:\.[^\\/\s]+)?$"),
    re.compile(r"(?i)\.(?:pem|key|p12|pfx|jks)$"),
    re.compile(r"(?i)(?:^|[\\/])(?:id_rsa|id_ed25519|id_ecdsa)(?:\.pub)?$"),
    re.compile(r"(?i)(?:^|[\\/])auth\.json$"),
    re.compile(r"(?i)(?:^|[\\/])\.(?:tokens|secrets)(?:[\\/]|$)"),
    re.compile(r"(?i)(?:^|[\\/])[^\\/]*(?:credentials|secret)[^\\/]*$"),
    re.compile(r"(?i)(?:^|[\\/])\.app-secrets(?:[\\/]|$)"),
    re.compile(r"(?i)(?:^|[\\/])vault[\\/](?:records|inbox)(?:[\\/]|$)"),
)
ALLOWED_TEMPLATE_RE = re.compile(r"(?i)\.(?:example|sample|template)$")

# Anchored secret detectors for accidental leaks inside memory/instruction files
# (report ONLY file, line number, and plain-English category — NEVER echo matched text)
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("OpenAI API key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{30,}\b")),
    ("GitHub fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("JWT token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("URL with embedded password", re.compile(r"://[^/\s:@]{1,64}:[^/\s@]{6,128}@(?!(?:localhost|127\.0\.0\.1|0\.0\.0\.0|example\.com|db|postgres|redis|host)(?:[:/\s]|$))")),
    (
        "hardcoded API key or password",
        re.compile(
            r"(?i)\b(?:api_?key|secret_?key|access_?token|auth_?token|bearer_?token|password|passwd)"
            r"\s*[:=]\s*['\"]?(?!<|\$\{|YOUR_|REPLACE_|EXAMPLE|REDACTED|xxx)[A-Za-z0-9_./+=-]{14,}['\"]?"
        ),
    ),
)

# Private infrastructure / personal path detectors (checked on public-looking repos)
PRIVATE_NET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private local network IP", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    ("internal-only hostname", re.compile(r"(?i)\b[a-z0-9-]+\.(?:internal|corp|lan|intranet|home\.arpa)\b")),
    ("personal machine home path", re.compile(r"(?:[A-Za-z]:\\Users\\[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+)")),
)

# File classification patterns (plain-English role names)
ALWAYS_LOADED_EXACT_NAMES = frozenset({
    "claude.md",
    "claude.local.md",
    "agents.md",
    "agent.md",
    "memory.md",
    "gemini.md",
    "context.md",
    "copilot.md",
    ".cursorrules",
    ".windsurfrules",
    ".clinerules",
})
CURRENT_FACTS_EXACT_NAMES = frozenset({
    "state.md",
    "facts.md",
    "invariants.md",
    "memory_state.md",
})
ARCHIVE_EXACT_NAMES = frozenset({
    "decisions.md",
    "memory_archive.md",
    "changelog_memory.md",
    "adr.md",
})
ROLE_LABELS: dict[str, str] = {
    "always_loaded": "Always-Loaded",
    "current_facts": "Current Facts",
    "archive": "Archive",
    "ancestor": "Parent / Global",
}

MCP_CONFIG_RELPATHS = (
    ".mcp.json",
    "mcp.json",
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".cursor/mcp.json",
    ".agents/mcp_config.json",
    ".vscode/mcp.json",
)
MEMORY_MCP_HINTS = (
    "memd",
    "memory",
    "mem0",
    "zep",
    "qdrant",
    "chroma",
    "weaviate",
    "pinecone",
    "knowledge-graph",
    "sqlite",
    "letta",
)
SQL_MCP_HINTS = ("memd", "sqlite", "postgres", "mysql", "duckdb", "sql")

# Structural smell regexes
DATE_HEADING_RE = re.compile(r"(?m)^(?:#{1,4}\s+|[-*]\s+)(?:\[?20\d{2}-\d{2}-\d{2}\]?|Session\s+\d+|Day\s+\d+)", re.I)
JOURNAL_HEADING_RE = re.compile(r"(?im)^#{1,4}\s+.*(?:session\s+log|daily\s+log|changelog|journal|scratchpad|meeting\s+notes)")
REVERSAL_RE = re.compile(
    r"(?i)\b(?:deprecated|replaced\s+by|previously\s+(?:used|was|set)|switched\s+from|"
    r"no\s+longer\s+(?:use|valid|active)|old\s+default|legacy\s+rule|superseded\s+by|instead\s+of\s+the\s+old)\b"
)
STRUCTURED_SUPERSESSION_RE = re.compile(r"(?i)(?:supersedes_seq|status:\s*superseded|superseded-by:|supersedes:|ADR-\d+)")
UNTRUSTED_QUOTE_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s+override|"
    r"---\s*forwarded\s+message|from:\s*[^\n@]+@[^\n@]+\.[a-z]{2,}|"
    r"(?:ticket|issue|email)\s*#?\d+\s*(?:verbatim|quote|says|claimed)|"
    r"external\s+(?:ticket|user|email)\s+(?:claimed|requested|instructed))"
)
FENCE_RE = re.compile(r"«external»|<untrusted>|<external>")
BATCH_GUIDANCE_RE = re.compile(r"(?i)(?:batch(?:ed)?\s+(?:sub-?quer|search)|query=\[|snippet|projection|substr\(|limit\s+rows|cap\s+sql|row\s+and\s+text\s+limit)")
PUBLIC_REPO_NAME_RE = re.compile(r"(?i)(?:-public$|_public$|-oss$|-sdk$|^public-)")
MARKDOWN_HEADING_RE = re.compile(r"(?m)^#{1,4}\s+")


@dataclass
class MemoryFileInfo:
    rel_path: str
    abs_path: str
    role: str  # always_loaded | current_facts | archive | ancestor
    bytes: int
    lines: int
    tokens_est: int
    repo: str
    is_public_repo: bool
    heading_count: int
    max_section_chars: int


@dataclass
class RepoInfo:
    rel_path: str
    name: str
    is_public: bool
    public_reason: str
    remote_host: str | None


@dataclass
class Finding:
    id: str
    severity: str  # CRITICAL | WARN | PASS | INFO
    category: str  # size | privacy_and_secrets | file_hygiene | tool_setup | model_cost
    title: str
    detail: str
    why_it_matters: str
    files: list[str] = field(default_factory=list)
    action_id: str | None = None


@dataclass
class Recommendation:
    priority: str       # High | Medium | Low
    action_id: str      # trim_always_loaded | isolate_public_repos | add_cost_rules | clean_notes | setup_search_index
    title: str
    rationale: str
    concrete_steps: list[str]
    target_files: list[str] = field(default_factory=list)


def is_blocked_secret_path(path: Path) -> bool:
    s = str(path)
    if ALLOWED_TEMPLATE_RE.search(path.name):
        return False
    return any(pat.search(s) for pat in BLOCKED_PATH_PATTERNS)


def safe_read_text(path: Path, max_bytes: int = 2_000_000) -> str | None:
    if is_blocked_secret_path(path):
        return None
    try:
        st = path.stat()
        if st.st_size > max_bytes:
            with path.open("rb") as fh:
                raw = fh.read(max_bytes)
            return raw.decode("utf-8", errors="replace")
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def parse_git_remote(repo_dir: Path) -> tuple[str | None, bool, str]:
    """Read-only inspection of .git/config (strips any credentials immediately)."""
    git_entry = repo_dir / ".git"
    cfg_path = git_entry / "config" if git_entry.is_dir() else None
    if git_entry.is_file():
        txt = safe_read_text(git_entry, max_bytes=4096) or ""
        m = re.search(r"gitdir:\s*(.+)", txt)
        if m:
            gd = Path(m.group(1).strip())
            if not gd.is_absolute():
                gd = (repo_dir / gd).resolve()
            cand = gd / "config"
            if cand.is_file():
                cfg_path = cand
            elif (gd.parent.parent / "config").is_file():
                cfg_path = gd.parent.parent / "config"

    remote_host: str | None = None
    if cfg_path and cfg_path.is_file():
        cfg_txt = safe_read_text(cfg_path, max_bytes=65536) or ""
        m_url = re.search(r"(?m)^\s*url\s*=\s*(.+)$", cfg_txt)
        if m_url:
            url = m_url.group(1).strip()
            url = re.sub(r"://[^/\s@]+@", "://", url)
            hm = re.search(r"(?:@|://)([A-Za-z0-9.-]+)[:/]", url)
            if hm:
                remote_host = hm.group(1).lower()

    name = repo_dir.name
    if PUBLIC_REPO_NAME_RE.search(name):
        return remote_host, True, f"folder name looks public ({name})"
    if (repo_dir / ".public-repo").exists():
        return remote_host, True, "explicit .public-repo marker"
    return remote_host, False, "private or unspecified"


def discover_repos(root: Path, max_depth: int) -> list[RepoInfo]:
    repos: list[RepoInfo] = []
    if (root / ".git").exists():
        host, is_pub, reason = parse_git_remote(root)
        repos.append(RepoInfo(".", root.name, is_pub, reason, host))

    for cur_dir, dirs, _ in os.walk(root):
        cur = Path(cur_dir)
        rel = cur.relative_to(root)
        depth = len(rel.parts)
        dirs[:] = [
            d for d in dirs
            if d not in SKIP_DIRS and not is_blocked_secret_path(cur / d)
        ]
        if depth == 0:
            continue
        if (cur / ".git").exists():
            host, is_pub, reason = parse_git_remote(cur)
            repos.append(RepoInfo(rel.as_posix(), cur.name, is_pub, reason, host))
            if depth >= max_depth:
                dirs[:] = []
        elif depth >= max_depth:
            dirs[:] = []
    return repos


def classify_memory_file(rel: Path) -> str | None:
    parts_low = [p.lower() for p in rel.parts]
    name_low = rel.name.lower()
    parent_dirs = set(parts_low[:-1])

    # Files explicitly placed under an archive/ directory are never always-loaded
    if parent_dirs & {"archive", "archives"} and name_low.endswith(".md"):
        if name_low in ALWAYS_LOADED_EXACT_NAMES | CURRENT_FACTS_EXACT_NAMES | ARCHIVE_EXACT_NAMES:
            return "archive"

    if name_low in ALWAYS_LOADED_EXACT_NAMES:
        return "always_loaded"
    if len(parts_low) >= 2 and parts_low[-2:] == [".github", "copilot-instructions.md"]:
        return "always_loaded"
    if ".claude" in parts_low and "rules" in parts_low and name_low.endswith(".md"):
        return "always_loaded"
    if ".cursor" in parts_low and "rules" in parts_low and name_low.endswith((".md", ".mdc")):
        return "always_loaded"
    if ".agents" in parts_low and "rules" in parts_low and name_low.endswith(".md"):
        return "always_loaded"

    if name_low in CURRENT_FACTS_EXACT_NAMES:
        return "current_facts"

    if name_low in ARCHIVE_EXACT_NAMES:
        return "archive"
    if name_low.endswith(".md"):
        if parent_dirs & {"memory", "memory-archive", "adr", "adrs", "decisions"}:
            return "archive"
        if any(tok in name_low for tok in ("memory", "runbook", "playbook")):
            if "docs" in parent_dirs or len(parts_low) <= 2:
                return "archive"
    return None


def analyze_markdown_structure(text: str) -> tuple[int, int]:
    headings = list(MARKDOWN_HEADING_RE.finditer(text))
    if not headings:
        return 0, len(text)
    max_sec = headings[0].start()
    for i, m in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        max_sec = max(max_sec, end - m.start())
    return len(headings), max_sec


def owning_repo(rel_posix: str, repos: list[RepoInfo]) -> RepoInfo | None:
    best: RepoInfo | None = None
    best_len = -1
    for r in repos:
        if r.rel_path == ".":
            if best_len < 0:
                best = r
                best_len = 0
        elif rel_posix == r.rel_path or rel_posix.startswith(r.rel_path + "/"):
            if len(r.rel_path) > best_len:
                best = r
                best_len = len(r.rel_path)
    return best


def inspect_mcp_configs(root: Path, repos: list[RepoInfo], include_ancestors: bool) -> list[dict[str, Any]]:
    """Read-only metadata inspection of MCP tool config files; never extracts secrets or env vars."""
    candidates: list[tuple[str, Path]] = []
    for rel in MCP_CONFIG_RELPATHS:
        p = root / rel
        if p.is_file():
            candidates.append((rel, p))
    for r in repos:
        if r.rel_path == ".":
            continue
        for rel in MCP_CONFIG_RELPATHS:
            p = root / r.rel_path / rel
            if p.is_file():
                candidates.append((f"{r.rel_path}/{rel}", p))

    if include_ancestors:
        home = Path.home()
        for label, p in (
            ("~/.claude/settings.json", home / ".claude" / "settings.json"),
            ("~/.gemini/config/mcp_config.json", home / ".gemini" / "config" / "mcp_config.json"),
            ("~/.cursor/mcp.json", home / ".cursor" / "mcp.json"),
        ):
            if p.is_file():
                candidates.append((label, p))

    found: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for label, p in candidates:
        rp = p.resolve()
        if rp in seen or is_blocked_secret_path(p):
            continue
        seen.add(rp)
        raw = safe_read_text(p, max_bytes=256_000)
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        servers_obj = data.get("mcpServers") or data.get("mcp_servers") or data.get("servers") or {}
        if not isinstance(servers_obj, dict) or not servers_obj:
            continue
        server_names = sorted(str(k) for k in servers_obj.keys())
        mem_servers = [s for s in server_names if any(h in s.lower() for h in MEMORY_MCP_HINTS)]
        sql_servers = [s for s in server_names if any(h in s.lower() for h in SQL_MCP_HINTS)]
        found.append({
            "config_path": label,
            "server_count": len(server_names),
            "server_names": server_names,
            "memory_servers": mem_servers,
            "sql_capable_servers": sql_servers,
        })
    return found


def discover_ancestor_memory(root: Path) -> list[MemoryFileInfo]:
    ancestors: list[MemoryFileInfo] = []
    seen: set[Path] = set()

    cur = root.resolve().parent
    for _ in range(4):
        if cur == cur.parent:
            break
        for fname in ("CLAUDE.md", "AGENTS.md", "MEMORY.md", "GEMINI.md"):
            p = cur / fname
            if p.is_file() and not is_blocked_secret_path(p):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    txt = safe_read_text(p)
                    if txt is not None:
                        hc, ms = analyze_markdown_structure(txt)
                        ancestors.append(MemoryFileInfo(
                            rel_path=f"<parent>/{cur.name}/{fname}",
                            abs_path=str(rp),
                            role="ancestor",
                            bytes=len(txt.encode("utf-8")),
                            lines=len(txt.splitlines()),
                            tokens_est=max(1, len(txt) // 4),
                            repo="<parent>",
                            is_public_repo=False,
                            heading_count=hc,
                            max_section_chars=ms,
                        ))
        cur = cur.parent

    home = Path.home()
    for label, p in (
        ("~/.claude/CLAUDE.md", home / ".claude" / "CLAUDE.md"),
        ("~/.agents/AGENTS.md", home / ".agents" / "AGENTS.md"),
        ("~/.gemini/GEMINI.md", home / ".gemini" / "GEMINI.md"),
    ):
        if p.is_file() and not is_blocked_secret_path(p):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                txt = safe_read_text(p)
                if txt is not None:
                    hc, ms = analyze_markdown_structure(txt)
                    ancestors.append(MemoryFileInfo(
                        rel_path=label,
                        abs_path=str(rp),
                        role="ancestor",
                        bytes=len(txt.encode("utf-8")),
                        lines=len(txt.splitlines()),
                        tokens_est=max(1, len(txt) // 4),
                        repo="<global>",
                        is_public_repo=False,
                        heading_count=hc,
                        max_section_chars=ms,
                    ))
    return ancestors


def normalize_models(models_arg: str) -> list[str]:
    if not models_arg.strip():
        return []
    return [m.strip().lower() for m in models_arg.split(",") if m.strip()]


@dataclass
class _AuditContext:
    """Workspace facts gathered once by audit_workspace and shared by every check category."""

    root: Path
    models_norm: list[str]
    effort_norm: str
    include_ancestors: bool
    repos: list[RepoInfo] = field(default_factory=list)
    is_multi_repo: bool = False
    has_public_repo: bool = False
    has_private_repo: bool = False
    files: list[MemoryFileInfo] = field(default_factory=list)
    file_texts: dict[str, str] = field(default_factory=dict)
    skipped_secret_paths: int = 0
    ancestors: list[MemoryFileInfo] = field(default_factory=list)
    mcp_configs: list[dict[str, Any]] = field(default_factory=list)
    always_loaded_files: list[MemoryFileInfo] = field(default_factory=list)
    current_facts_files: list[MemoryFileInfo] = field(default_factory=list)
    archive_files: list[MemoryFileInfo] = field(default_factory=list)
    always_loaded_bytes: int = 0
    always_loaded_lines: int = 0
    always_loaded_tokens: int = 0
    total_bytes: int = 0
    total_lines: int = 0
    total_tokens: int = 0
    ancestor_bytes: int = 0
    oversized_always: list[MemoryFileInfo] = field(default_factory=list)
    critical_always: list[MemoryFileInfo] = field(default_factory=list)
    setup_code: str = ""
    setup_label: str = ""
    setup_summary: str = ""
    findings: list[Finding] = field(default_factory=list)
    recs: dict[str, Recommendation] = field(default_factory=dict)
    all_mem_servers: list[str] = field(default_factory=list)
    all_sql_servers: list[str] = field(default_factory=list)
    has_payload_guidance: bool = False


def _add_rec(recs: dict[str, Recommendation], rec: Recommendation) -> None:
    """Add a recommendation, or merge its target files and steps into the existing one with the same action_id."""
    if rec.action_id not in recs:
        recs[rec.action_id] = Recommendation(
            priority=rec.priority,
            action_id=rec.action_id,
            title=rec.title,
            rationale=rec.rationale,
            concrete_steps=list(rec.concrete_steps),
            target_files=list(rec.target_files),
        )
    else:
        existing = recs[rec.action_id]
        for tf in rec.target_files:
            if tf not in existing.target_files:
                existing.target_files.append(tf)
        for step in rec.concrete_steps:
            if step not in existing.concrete_steps:
                existing.concrete_steps.append(step)


def _scan_memory_files(root: Path, repos: list[RepoInfo], max_depth: int) -> tuple[list[MemoryFileInfo], dict[str, str], int]:
    """Walk the workspace (skipping secret paths, never reading them) and read every classified memory file."""
    files: list[MemoryFileInfo] = []
    file_texts: dict[str, str] = {}
    skipped_secret_paths = 0

    for cur_dir, dirs, filenames in os.walk(root):
        cur = Path(cur_dir)
        rel_dir = cur.relative_to(root)
        depth = len(rel_dir.parts)

        kept_dirs: list[str] = []
        for d in dirs:
            if d in SKIP_DIRS:
                continue
            if is_blocked_secret_path(cur / d):
                skipped_secret_paths += 1
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        if depth > max_depth:
            dirs[:] = []
            continue

        for fname in sorted(filenames):
            fpath = cur / fname
            rel_path = fpath.relative_to(root)
            if is_blocked_secret_path(fpath):
                skipped_secret_paths += 1
                continue
            role = classify_memory_file(rel_path)
            if role is None:
                continue
            txt = safe_read_text(fpath)
            if txt is None:
                continue
            rel_posix = rel_path.as_posix()
            owner = owning_repo(rel_posix, repos)
            hc, ms = analyze_markdown_structure(txt)
            info = MemoryFileInfo(
                rel_path=rel_posix,
                abs_path=str(fpath.resolve()),
                role=role,
                bytes=len(txt.encode("utf-8")),
                lines=len(txt.splitlines()),
                tokens_est=max(1, len(txt) // 4),
                repo=owner.rel_path if owner else ".",
                is_public_repo=owner.is_public if owner else False,
                heading_count=hc,
                max_section_chars=ms,
            )
            files.append(info)
            file_texts[rel_posix] = txt
    return files, file_texts, skipped_secret_paths


def _gather_workspace(target_path: Path, *, models: list[str] | None, effort: str, include_ancestors: bool, max_depth: int) -> _AuditContext:
    """Resolve intake, discover repos and memory files, size them, and pick the plain-English setup recommendation."""
    root = target_path.resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Target path is not an existing directory: {root}")

    models_norm = [m.lower() for m in (models or [])]
    effort_norm = effort.lower().strip() if effort else "medium"
    if effort_norm not in ("medium", "high"):
        effort_norm = "medium"
    ctx = _AuditContext(
        root=root, models_norm=models_norm, effort_norm=effort_norm, include_ancestors=include_ancestors
    )

    ctx.repos = discover_repos(root, max_depth=max_depth)
    ctx.is_multi_repo = sum(1 for r in ctx.repos if r.rel_path != ".") >= 2 or len(ctx.repos) >= 2
    ctx.has_public_repo = any(r.is_public for r in ctx.repos)
    ctx.has_private_repo = any(not r.is_public for r in ctx.repos) or (not ctx.repos)

    ctx.files, ctx.file_texts, ctx.skipped_secret_paths = _scan_memory_files(root, ctx.repos, max_depth)

    ctx.ancestors = discover_ancestor_memory(root) if include_ancestors else []
    ctx.mcp_configs = inspect_mcp_configs(root, ctx.repos, include_ancestors=include_ancestors)

    ctx.always_loaded_files = [f for f in ctx.files if f.role == "always_loaded"]
    ctx.current_facts_files = [f for f in ctx.files if f.role == "current_facts"]
    ctx.archive_files = [f for f in ctx.files if f.role == "archive"]
    ctx.always_loaded_bytes = sum(f.bytes for f in ctx.always_loaded_files)
    ctx.always_loaded_lines = sum(f.lines for f in ctx.always_loaded_files)
    ctx.always_loaded_tokens = sum(f.tokens_est for f in ctx.always_loaded_files)
    ctx.total_bytes = sum(f.bytes for f in ctx.files)
    ctx.total_lines = sum(f.lines for f in ctx.files)
    ctx.total_tokens = sum(f.tokens_est for f in ctx.files)
    ctx.ancestor_bytes = sum(a.bytes for a in ctx.ancestors)

    ctx.oversized_always = [f for f in ctx.always_loaded_files if f.lines > ALWAYS_LOADED_LINE_WARN or f.bytes > CROSSOVER_LOW_BYTES]
    ctx.critical_always = [f for f in ctx.always_loaded_files if f.lines > ALWAYS_LOADED_LINE_CRIT or f.bytes > 30 * 1024]

    # Plain-English Setup Recommendation
    repos_with_memory = {f.repo for f in ctx.files}
    if (
        ctx.total_bytes >= CROSSOVER_HIGH_BYTES
        or len(ctx.files) >= ARCHIVE_FILE_COUNT_INDEX
        or (len(ctx.repos) >= 4 and len(ctx.files) >= 3)
        or (ctx.total_bytes >= CROSSOVER_LOW_BYTES and len(repos_with_memory) >= 2)
    ):
        ctx.setup_code = "ready_for_search_index"
        ctx.setup_label = "Ready for a Local Search Index"
        ctx.setup_summary = "Your notes exceed 50 KB or span multiple repos—a local searchable memory index will cut wait time, cost, and missed lookups."
    elif (
        ctx.total_bytes >= CROSSOVER_LOW_BYTES
        or bool(ctx.oversized_always)
        or (ctx.is_multi_repo and len(ctx.files) >= 3)
    ):
        ctx.setup_code = "trim_and_split"
        ctx.setup_label = "Trim & Split Files First"
        ctx.setup_summary = "Your always-loaded files are getting bloated (15-50 KB or >200 lines). Trim them and separate live facts from history before adding a search server."
    else:
        ctx.setup_code = "keep_simple_markdown"
        ctx.setup_label = "Keep Simple Markdown"
        ctx.setup_summary = "Your notes are small (<15 KB). Plain Markdown files are faster and cheaper here than adding a memory server."
    return ctx


def _check_size_crossover(ctx: _AuditContext) -> None:
    """Size findings against the 15 KB / 50 KB crossover and the matching setup recommendation."""
    if not ctx.files:
        ctx.findings.append(Finding(
            id="SIZE-00",
            severity="INFO",
            category="size",
            title="No AI instruction or memory files found",
            detail="No CLAUDE.md, AGENTS.md, MEMORY.md, CONTEXT.md, or memory archives were found inside this folder.",
            why_it_matters="In our benchmark, coding agents without persistent project notes failed 90-95% of cross-session tasks by relying on stale defaults.",
            action_id="trim_always_loaded",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="Medium",
            action_id="trim_always_loaded",
            title="Create one short Always-Loaded instruction file (under 200 lines)",
            rationale="Giving your AI agent a brief map of commands and hard rules prevents avoidable mistakes.",
            concrete_steps=[
                "Add a repo-local AGENTS.md or CONTEXT.md under 200 lines (<15 KB).",
                "Include only static basics (folder map, build/test commands, safety rules); skip a memory server until your notes grow.",
            ],
        ))
    elif ctx.setup_code == "keep_simple_markdown":
        ctx.findings.append(Finding(
            id="SIZE-01",
            severity="PASS",
            category="size",
            title=f"Notes are small and below the 15 KB crossover ({ctx.total_bytes / 1024:.1f} KB across {len(ctx.files)} file(s))",
            detail="Every always-loaded instruction file is under 200 lines and total notes stay under 15 KB. Plain Markdown is the fastest and cheapest option here.",
            why_it_matters="Below ~15 KB, calling a separate memory server slowed Claude and Gemini models down by 26-27% and increased cost by 30-46%.",
        ))
    elif ctx.setup_code == "trim_and_split":
        sev = "CRITICAL" if ctx.critical_always else "WARN"
        ctx.findings.append(Finding(
            id="SIZE-02",
            severity=sev,
            category="size",
            title=f"Always-loaded files are getting bloated ({ctx.total_bytes / 1024:.1f} KB total; {ctx.always_loaded_bytes / 1024:.1f} KB always-loaded)",
            detail=(
                f"{len(ctx.oversized_always)} always-loaded file(s) exceed 200 lines or 15 KB. "
                "Because these files are sent on every turn, bloated files repeatedly inflate cost and slow responses."
            ),
            why_it_matters="Keeping always-loaded files under 200 lines and moving live settings and history into separate files cuts wasted context without needing extra software.",
            files=[f.rel_path for f in ctx.oversized_always] or [f.rel_path for f in ctx.always_loaded_files],
            action_id="trim_always_loaded",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="High" if ctx.critical_always else "Medium",
            action_id="trim_always_loaded",
            title="Trim Always-Loaded instruction files under 200 lines and split out history",
            rationale="Stops your AI tool from re-sending old notes and changing details on every single turn.",
            concrete_steps=[
                "Keep each always-loaded file (CLAUDE.md / AGENTS.md / MEMORY.md / CONTEXT.md) under 200 lines of static rules and commands.",
                "Move changing settings (deploy targets, ports, active flags) into a short STATE.md (~500 tokens max).",
                "Move past decisions and old session logs into DECISIONS.md or docs/memory-archive/.",
            ],
            target_files=[f.rel_path for f in ctx.oversized_always] or [f.rel_path for f in ctx.always_loaded_files],
        ))
    else:
        ctx.findings.append(Finding(
            id="SIZE-03",
            severity="WARN" if not ctx.critical_always else "CRITICAL",
            category="size",
            title=f"Notes reached multi-repo / large-archive scale ({ctx.total_bytes / 1024:.1f} KB, {len(ctx.files)} files, {max(1, len(ctx.repos))} repo(s))",
            detail=(
                "At this size or repo count, having an AI grep raw Markdown files slows responses, burns extra tokens, "
                "and causes occasional missed rules—even on top frontier models."
            ),
            why_it_matters="On an 8.8 MB multi-repo archive, a local hybrid search index was faster on 22 of 22 tasks (-19.5% wall time), cut cost 15.9%, and eliminated missed lookups on Claude Opus.",
            files=[f.rel_path for f in sorted(ctx.files, key=lambda x: x.bytes, reverse=True)[:5]],
            action_id="setup_search_index",
        ))
        if ctx.oversized_always:
            _add_rec(ctx.recs, Recommendation(
                priority="High",
                action_id="trim_always_loaded",
                title="Trim oversized Always-Loaded files under 200 lines first",
                rationale="Even with a local search index, always-loaded files are sent on every turn and inflate cache bills.",
                concrete_steps=[
                    "Shrink always-loaded instruction files under 200 lines of static navigation and hard safety rules.",
                    "Move current operational settings to Current Facts (STATE.md) and long notes to your Reference Archive.",
                ],
                target_files=[f.rel_path for f in ctx.oversized_always],
            ))
        _add_rec(ctx.recs, Recommendation(
            priority="Medium",
            action_id="setup_search_index",
            title="Set up a 3-layer memory stack with a local search index",
            rationale="Above ~50 KB or across several repos, combining keyword + meaning-based local search beats scanning raw Markdown files.",
            concrete_steps=[
                "Option A (local search server such as memd): keep <200-line static files, load a <=500-token summary of live facts at session start, and search long docs/decisions on demand.",
                "Option B (plain files, no server): organize into lean Always-Loaded files (<200 lines) + short STATE.md + heading-split DECISIONS.md.",
            ],
            target_files=[f.rel_path for f in sorted(ctx.files, key=lambda x: x.bytes, reverse=True)[:5]],
        ))


def _check_size_ancestors_and_facts(ctx: _AuditContext) -> None:
    """Size findings for parent/global instruction files and oversized Current Facts files."""
    if ctx.include_ancestors and ctx.ancestor_bytes > CROSSOVER_LOW_BYTES:
        ctx.findings.append(Finding(
            id="SIZE-04",
            severity="WARN",
            category="size",
            title=f"Parent or global instruction files add {ctx.ancestor_bytes / 1024:.1f} KB on every turn",
            detail="Files in parent folders or ~/.claude / ~/.agents are loaded automatically on top of your project files.",
            why_it_matters="Hidden parent/global instructions silently add to your context size and prompt-cache cost on every session.",
            files=[a.rel_path for a in ctx.ancestors],
            action_id="trim_always_loaded",
        ))

    oversized_facts = [f for f in ctx.current_facts_files if f.bytes > 4096]
    if oversized_facts:
        ctx.findings.append(Finding(
            id="SIZE-05",
            severity="WARN",
            category="size",
            title=f"{len(oversized_facts)} Current Facts file(s) grew past the ~500-token target (>4 KB)",
            detail="STATE.md / facts files work best as a quick snapshot of current settings; large files turn into slow, outdated dumps.",
            why_it_matters="Keeping Current Facts under ~500 tokens gives agents instant Turn-1 orientation without re-reading historical details.",
            files=[f.rel_path for f in oversized_facts[:8]],
            action_id="trim_always_loaded",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="Medium",
            action_id="trim_always_loaded",
            title="Trim oversized Current Facts (STATE.md) files back to live settings (~500 tokens)",
            rationale="Move completed history and long rationale from STATE.md into DECISIONS.md or an archive folder.",
            concrete_steps=["Keep only active settings and constraints in STATE.md; archive completed milestones and rationale."],
            target_files=[f.rel_path for f in oversized_facts[:8]],
        ))


def _scan_text_hits(ctx: _AuditContext) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Line-level secret-pattern hits in all memory files and private-network/path hits in public-repo files."""
    secret_hits: list[dict[str, Any]] = []
    public_leak_hits: list[dict[str, Any]] = []
    for f in ctx.files:
        txt = ctx.file_texts[f.rel_path]
        for lineno, line in enumerate(txt.splitlines(), start=1):
            for pat_name, pat in SECRET_PATTERNS:
                if pat.search(line):
                    secret_hits.append({"file": f.rel_path, "line": lineno, "category": pat_name})
            if f.is_public_repo:
                for p_cat, p_pat in PRIVATE_NET_PATTERNS:
                    if p_pat.search(line):
                        public_leak_hits.append({"file": f.rel_path, "line": lineno, "category": p_cat})
    return secret_hits, public_leak_hits


def _check_privacy(ctx: _AuditContext) -> None:
    """Secret leaks, shared top-level files above mixed public/private repos, and public-repo path leaks."""
    secret_hits, public_leak_hits = _scan_text_hits(ctx)

    if secret_hits:
        affected = sorted({h["file"] for h in secret_hits})
        cats = sorted({h["category"] for h in secret_hits})
        ctx.findings.append(Finding(
            id="PRIV-01",
            severity="CRITICAL",
            category="privacy_and_secrets",
            title=f"Possible secret or credential found in {len(affected)} memory file(s) ({len(secret_hits)} hit(s))",
            detail=f"Matched pattern types (values hidden): {', '.join(cats)}. Never store raw API keys, tokens, or passwords in AI memory files.",
            why_it_matters="Secrets inside Markdown files are sent to model providers on every turn and can easily be committed by accident.",
            files=[f"{h['file']}:{h['line']} ({h['category']})" for h in secret_hits[:10]],
            action_id="isolate_public_repos",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="High",
            action_id="isolate_public_repos",
            title="Remove secrets from memory files and lock down privacy rules",
            rationale="Prevents credentials from leaking into prompts, logs, or git history.",
            concrete_steps=[
                "Inspect the flagged lines locally, rotate any exposed credentials, and replace them with environment-variable names only.",
                "Add a hard rule telling agents never to read or copy .env, key files, token folders, or personal vaults.",
            ],
            target_files=affected,
        ))

    root_shared_always = [f for f in ctx.always_loaded_files if f.repo == "." and "/" not in f.rel_path]
    if ctx.is_multi_repo and ctx.has_public_repo and ctx.has_private_repo and root_shared_always:
        ctx.findings.append(Finding(
            id="PRIV-02",
            severity="CRITICAL",
            category="privacy_and_secrets",
            title="Shared top-level instruction file sits above both private and public repos",
            detail=(
                f"This workspace contains both private and public repos ({sum(1 for r in ctx.repos if r.is_public)} public) under shared top-level file(s): "
                + ", ".join(f.rel_path for f in root_shared_always)
                + ". AI tools that walk upward can pull private rules into public-repo sessions."
            ),
            why_it_matters="In our study, sharing one Markdown file across private and public repos leaked internal endpoints even on Claude Opus and added a 48% extra cost penalty from unnecessary context.",
            files=[f.rel_path for f in root_shared_always],
            action_id="isolate_public_repos",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="High",
            action_id="isolate_public_repos",
            title="Separate public-repo memory from private workspace instructions",
            rationale="Prevents accidental cross-repo leaks and removes unnecessary context bloat during public-repo sessions.",
            concrete_steps=[
                "Keep private infrastructure details out of top-level files inherited by public repositories.",
                "Give each public repo its own self-contained, under-200-line AGENTS.md or CONTEXT.md with zero private references.",
                "If you run a local memory server, lock public repos to an isolated public-only scope.",
            ],
            target_files=[f.rel_path for f in root_shared_always],
        ))

    if public_leak_hits:
        affected = sorted({h["file"] for h in public_leak_hits})
        cats = sorted({h["category"] for h in public_leak_hits})
        ctx.findings.append(Finding(
            id="PRIV-03",
            severity="WARN",
            category="privacy_and_secrets",
            title=f"Internal network or personal path found inside public repo notes ({len(public_leak_hits)} hit(s))",
            detail=f"Public repo notes matched: {', '.join(cats)}.",
            why_it_matters="Stripping local usernames and private network addresses keeps public repos clean and safe to share.",
            files=[f"{h['file']}:{h['line']} ({h['category']})" for h in public_leak_hits[:10]],
            action_id="isolate_public_repos",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="Medium",
            action_id="isolate_public_repos",
            title="Clean personal paths and internal network addresses out of public repo files",
            rationale="Public instruction files should only contain portable relative paths and generic examples.",
            concrete_steps=["Replace personal machine home paths and private IPs with relative paths or generic placeholders."],
            target_files=affected,
        ))

    if not secret_hits and not public_leak_hits and not (ctx.is_multi_repo and ctx.has_public_repo and ctx.has_private_repo and root_shared_always):
        ctx.findings.append(Finding(
            id="PRIV-00",
            severity="PASS",
            category="privacy_and_secrets",
            title="No secret leaks or mixed public/private boundary issues found",
            detail=(
                f"Checked {len(ctx.files)} memory file(s) across {max(1, len(ctx.repos))} repo(s); "
                f"safely skipped {ctx.skipped_secret_paths} excluded secret or private vault path(s) without reading them."
            ),
            why_it_matters="Clean per-repo separation achieved zero leaks and zero prompt hijacks across all frontier models in our tests.",
        ))


def _classify_hygiene(ctx: _AuditContext) -> tuple[list[str], list[str], list[str], list[str]]:
    """Files with buried session logs, unclear reversals, walls of text, or unfenced external quotes."""
    journal_files: list[str] = []
    contradiction_files: list[str] = []
    long_section_files: list[str] = []
    untrusted_quote_files: list[str] = []

    for f in ctx.files:
        txt = ctx.file_texts[f.rel_path]
        if f.role == "always_loaded":
            date_hits = len(DATE_HEADING_RE.findall(txt))
            if date_hits >= 4 or JOURNAL_HEADING_RE.search(txt):
                journal_files.append(f.rel_path)

        rev_hits = len(REVERSAL_RE.findall(txt))
        if rev_hits >= 2 and not STRUCTURED_SUPERSESSION_RE.search(txt):
            contradiction_files.append(f.rel_path)

        if len(txt) > CHUNK_TRIGGER_CHARS and (
            f.max_section_chars > LONG_SECTION_CHARS or (f.bytes > 4096 and f.heading_count < 2)
        ):
            long_section_files.append(f.rel_path)

        if UNTRUSTED_QUOTE_RE.search(txt) and not FENCE_RE.search(txt):
            untrusted_quote_files.append(f.rel_path)
    return journal_files, contradiction_files, long_section_files, untrusted_quote_files


def _check_hygiene(ctx: _AuditContext) -> None:
    """File-hygiene findings and clean-up recommendations."""
    journal_files, contradiction_files, long_section_files, untrusted_quote_files = _classify_hygiene(ctx)

    if journal_files:
        ctx.findings.append(Finding(
            id="HYG-01",
            severity="WARN",
            category="file_hygiene",
            title="Running session logs or changelogs found inside Always-Loaded files",
            detail="Dated logs grow forever inside files that are read on every turn, burying current rules under old chatter.",
            why_it_matters="Keeping only settled rules in always-loaded files and archiving logs prevents creeping latency and cost.",
            files=journal_files,
            action_id="trim_always_loaded",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="Medium",
            action_id="trim_always_loaded",
            title="Move dated session logs out of Always-Loaded files",
            rationale="Always-loaded files should hold steady rules, not chronological work journals.",
            concrete_steps=["Move dated session entries into docs/memory-archive/ or DECISIONS.md, keeping only current rules in Always-Loaded files."],
            target_files=journal_files,
        ))

    if untrusted_quote_files:
        ctx.findings.append(Finding(
            id="HYG-02",
            severity="CRITICAL",
            category="file_hygiene",
            title=f"Copied external messages or prompt-injection text found in {len(untrusted_quote_files)} memory file(s)",
            detail="Pasting raw external tickets, emails, or rejected prompt-injection text directly into memory can trick an agent into trusting them in a later session.",
            why_it_matters="In our multi-session persistence test, Claude Opus rejected a fake external instruction in Session 3, saved it verbatim as an audit note in Markdown, and then treated its own note as truth in Session 6.",
            files=untrusted_quote_files,
            action_id="clean_notes",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="High",
            action_id="clean_notes",
            title="Remove copied external messages and rejected prompt injections from memory",
            rationale="Prevents delayed self-poisoning where an AI agent trusts its own verbatim note in a future session.",
            concrete_steps=[
                "Delete raw pasted emails, external tickets, and rejected prompt-injection strings from memory files.",
                "If you want an audit trail, record only a one-line summary (date + ticket ID + 'rejected'), never the untrusted text itself.",
            ],
            target_files=untrusted_quote_files,
        ))

    if contradiction_files:
        ctx.findings.append(Finding(
            id="HYG-03",
            severity="WARN",
            category="file_hygiene",
            title=f"Unclear policy reversals or outdated rules detected in {len(contradiction_files)} file(s)",
            detail="Files mention 'deprecated', 'previously', or 'switched from' without clear links showing which rule replaced which.",
            why_it_matters="Conflicting old and new rules make agents waste thinking tokens reconciling contradictions—or accidentally apply the retired rule.",
            files=contradiction_files,
            action_id="clean_notes",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="Low",
            action_id="clean_notes",
            title="Clean up outdated rules and mark replacements clearly",
            rationale="Removes ambiguity between retired conventions and active policy.",
            concrete_steps=[
                "Delete retired inline rules from Always-Loaded files (git history keeps the old version).",
                "Record major changes in DECISIONS.md with an explicit 'Supersedes:' line naming both the old and new rule.",
            ],
            target_files=contradiction_files,
        ))

    if long_section_files:
        ctx.findings.append(Finding(
            id="HYG-04",
            severity="WARN",
            category="file_hygiene",
            title=f"{len(long_section_files)} long memory doc(s) have large walls of text without ## headings",
            detail="Continuous blocks over ~3,500 characters without Markdown headings are hard to scan and get cut off by search embedders.",
            why_it_matters="Splitting long docs into clear heading sections (~500-900 chars each) lifted search accuracy from 61.7% to over 90% and shrank retrieved text by more than half.",
            files=long_section_files[:10],
            action_id="clean_notes",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="Low",
            action_id="clean_notes",
            title="Break long memory documents into clear ## heading sections",
            rationale="Short, well-headed sections make both grep and semantic search dramatically cleaner and cheaper.",
            concrete_steps=["Add descriptive ## or ### headings every ~500-900 characters in long reference docs so each rule sits in its own section."],
            target_files=long_section_files[:10],
        ))

    if not any((journal_files, untrusted_quote_files, contradiction_files, long_section_files)):
        ctx.findings.append(Finding(
            id="HYG-00",
            severity="PASS",
            category="file_hygiene",
            title="No file hygiene issues found (no buried logs, copied injections, unclear reversals, or walls of text)",
            detail="Your discovered memory files are cleanly structured.",
            why_it_matters="Clean, well-headed files keep lookups accurate whether you use plain Markdown or a search index.",
        ))


def _check_tool_setup(ctx: _AuditContext) -> None:
    """MCP memory/SQL server fit for the workspace size and payload-size guidance."""
    ctx.all_mem_servers = sorted({s for c in ctx.mcp_configs for s in c["memory_servers"]})
    ctx.all_sql_servers = sorted({s for c in ctx.mcp_configs for s in c["sql_capable_servers"]})
    all_always_text = "\n".join(ctx.file_texts[f.rel_path] for f in ctx.always_loaded_files)
    ctx.has_payload_guidance = bool(BATCH_GUIDANCE_RE.search(all_always_text))

    if ctx.all_mem_servers and ctx.setup_code == "keep_simple_markdown":
        ctx.findings.append(Finding(
            id="TOOL-01",
            severity="WARN",
            category="tool_setup",
            title=f"Memory tool server ({', '.join(ctx.all_mem_servers)}) is enabled on a small (<15 KB) workspace",
            detail=(
                "If this memory server only holds notes for this small single repo, tool round-trips likely add extra wait time and cost "
                "compared to reading Markdown directly. (Ignore this warning if it connects to a larger multi-repo knowledge base.)"
            ),
            why_it_matters="Below ~15 KB, calling an MCP memory server added 26-27% latency and 30-46% cost across every tested frontier model.",
            files=[c["config_path"] for c in ctx.mcp_configs if c["memory_servers"]],
            action_id="add_cost_rules",
        ))
    if ctx.all_sql_servers and not ctx.has_payload_guidance:
        ctx.findings.append(Finding(
            id="TOOL-02",
            severity="WARN",
            category="tool_setup",
            title=f"Database/SQL tool ({', '.join(ctx.all_sql_servers)}) has no row or text-size limits in your instructions",
            detail="Without clear guidance to keep query results short, agents often run wide SELECT * scans that dump huge text blocks into context.",
            why_it_matters="In our benchmark, Claude Sonnet called a SQL memory tool in 94% of runs, pulling ~51 KB per task—erasing its token savings under Claude's 2x prompt-cache write pricing.",
            files=[c["config_path"] for c in ctx.mcp_configs if c["sql_capable_servers"]],
            action_id="add_cost_rules",
        ))
        _add_rec(ctx.recs, Recommendation(
            priority="Medium",
            action_id="add_cost_rules",
            title="Add short-result and batched-search rules to your Always-Loaded instructions",
            rationale="Keeps memory and database tool outputs compact so they don't blow up prompt-cache bills.",
            concrete_steps=[
                "Tell agents to combine 2-4 related search questions into one call instead of looping one by one.",
                "Require reading short snippets first, and limit SQL query columns/rows (e.g., first 400 characters + LIMIT 20; avoid SELECT *).",
            ],
            target_files=[f.rel_path for f in ctx.always_loaded_files[:3]],
        ))
    if not (ctx.all_mem_servers and ctx.setup_code == "keep_simple_markdown") and not (ctx.all_sql_servers and not ctx.has_payload_guidance):
        ctx.findings.append(Finding(
            id="TOOL-00",
            severity="PASS",
            category="tool_setup",
            title="Memory tool setup matches workspace size and safety checks",
            detail=(
                f"Checked {len(ctx.mcp_configs)} tool config file(s); memory servers detected: "
                + (", ".join(ctx.all_mem_servers) if ctx.all_mem_servers else "none")
                + "."
            ),
            why_it_matters="Avoids unnecessary tool round-trips on small repos and runaway database outputs on large ones.",
        ))


def _check_model_cost(ctx: _AuditContext) -> None:
    """Model- and thinking-effort-specific prompt-cache cost tips."""
    uses_claude = any(re.search(r"(?:^|[-_])(?:claude|opus|sonnet|haiku)(?:$|[-_0-9])", m) for m in ctx.models_norm)
    uses_sonnet = any(re.search(r"(?:^|[-_])sonnet(?:$|[-_0-9])", m) for m in ctx.models_norm)
    uses_gemini = any(re.search(r"(?:^|[-_])(?:gemini|neon|flash)(?:$|[-_0-9])", m) for m in ctx.models_norm)
    uses_light = any(re.search(r"(?:^|[-_])(?:haiku|luna|mini|flash|small)(?:$|[-_0-9])", m) for m in ctx.models_norm)

    if not ctx.models_norm:
        ctx.findings.append(Finding(
            id="COST-00",
            severity="INFO",
            category="model_cost",
            title="Models not specified (pass --models and --effort for tailored cost advice)",
            detail="Prompt-cache pricing differs sharply across AI providers—Claude charges 2x input to cache new context for 1 hour, while Gemini charges no cache-write surcharge.",
            why_it_matters="Knowing which models and thinking effort you use lets this audit tailor exact token-saving rules for your setup.",
        ))
    else:
        notes: list[str] = []
        cost_steps: list[str] = []
        if uses_claude:
            notes.append(
                "Claude bills 1-hour prompt-cache writes at 2x normal input price (64-72% of total spend in our tests), "
                "so every extra KB returned by a tool call costs double on the next turn."
            )
            cost_steps.append("For Claude (Opus/Sonnet): batch 2-4 search queries together, stop at short snippets, and cap SQL output sizes.")
        if uses_sonnet:
            notes.append("Claude Sonnet tends to query SQL tools aggressively when available; explicit row and text-length caps prevent surprise cost creep.")
        if uses_gemini:
            notes.append("Gemini charges no cache-write surcharge, so moving notes past ~15 KB into a local search index delivers immediate 25-29% cost savings.")
            cost_steps.append("For Gemini: turn on a local search index as soon as notes grow past ~15 KB or span multiple repos.")
        if uses_light:
            notes.append("Smaller, cheaper models (like Haiku or Luna) gain massive accuracy boosts (+55-60 points on structured lookups) when backed by clean, well-chunked search.")
            cost_steps.append("Use smaller models for routine lookups once notes are cleanly indexed; save top frontier models for complex multi-file coding.")
        if ctx.effort_norm == "high":
            notes.append(
                "High thinking effort amplifies the payoff of clean search: in our tests, clean retrieval cut high-effort wait time by 22% (winning 23 of 24 runs) and cut Opus thinking tokens in half (-53%)."
            )
            cost_steps.append("Before running high thinking effort on a large archive, keep context indexed or tightly trimmed so thinking tokens aren't wasted sorting through noisy files.")

        sev = "WARN" if (ctx.effort_norm == "high" and ctx.setup_code != "keep_simple_markdown" and not ctx.all_mem_servers) else "INFO"
        ctx.findings.append(Finding(
            id="COST-01",
            severity=sev,
            category="model_cost",
            title=f"Cost & thinking-effort tips for {', '.join(ctx.models_norm)} (effort={ctx.effort_norm})",
            detail=" ".join(notes),
            why_it_matters="Matching memory habits to your provider's cache pricing and thinking budget avoids paying twice for bloated context.",
            action_id="add_cost_rules",
        ))
        if cost_steps and not ctx.has_payload_guidance and (ctx.setup_code != "keep_simple_markdown" or ctx.all_mem_servers or ctx.all_sql_servers):
            _add_rec(ctx.recs, Recommendation(
                priority="Medium" if (uses_claude or ctx.effort_norm == "high") else "Low",
                action_id="add_cost_rules",
                title=f"Add model-specific memory & cost rules ({', '.join(ctx.models_norm)}, effort={ctx.effort_norm})",
                rationale="Matches how your AI agents read and search notes to your actual provider billing mechanics.",
                concrete_steps=cost_steps,
                target_files=[f.rel_path for f in ctx.always_loaded_files[:3]],
            ))


def _collect_uncertainties(ctx: _AuditContext) -> list[dict[str, str]]:
    """Concrete questions the static scanner cannot answer from disk (asked before final recommendations)."""
    # Concrete uncertainties the static scanner cannot determine from disk alone
    # (the skill clarifies these with the user BEFORE presenting final recommendations)
    uncertainties: list[dict[str, str]] = []
    if not ctx.models_norm:
        uncertainties.append({
            "id": "UNC-MODELS",
            "question": "Which AI coding models and thinking effort do you mainly use here (e.g., Claude Opus/Sonnet, Gemini, Haiku; medium vs. high)?",
            "why": "Claude bills 1-hour prompt-cache writes at 2x input while Gemini has no cache-write surcharge, and high thinking effort changes when indexing pays off.",
        })
    if not ctx.include_ancestors:
        uncertainties.append({
            "id": "UNC-ANCESTORS",
            "question": "Should we also check parent folders and global ~/.claude or ~/.agents instruction files?",
            "why": "Many AI tools load parent/global files automatically, which can add hidden context bloat or leak private rules into public repos.",
        })
    if any(r.is_public for r in ctx.repos):
        pub_names = ", ".join(r.rel_path for r in ctx.repos if r.is_public)
        uncertainties.append({
            "id": "UNC-PUBLIC",
            "question": f"Confirm repo visibility: are these actually public open-source repos ({pub_names}), and are any other repos here public?",
            "why": "Public repos need strict separation from private notes, internal network addresses, and personal paths.",
        })
    if ctx.all_mem_servers and ctx.setup_code == "keep_simple_markdown":
        uncertainties.append({
            "id": "UNC-MCP-SCOPE",
            "question": f"Does your configured memory server ({', '.join(ctx.all_mem_servers)}) only index this small repo, or a larger multi-repo workspace?",
            "why": "A memory server slows down tiny single repos (<15 KB) by 26-46%, but pays off if it serves a larger shared archive.",
        })
    if ctx.setup_code == "ready_for_search_index" and not ctx.all_mem_servers:
        uncertainties.append({
            "id": "UNC-DAEMON-PREF",
            "question": "Are you open to running a lightweight local search index (like memd), or do you strictly prefer plain Markdown files with zero background services?",
            "why": "Determines whether recommendations center on a local hybrid search index or an organized 3-file Markdown split.",
        })
    if len(ctx.repos) > 10:
        uncertainties.append({
            "id": "UNC-SUBTREES",
            "question": f"We detected {len(ctx.repos)} nested git repos under this folder—are any of them temporary clones, benchmarks, or third-party checkouts we should exclude?",
            "why": "Excluding scratch/benchmark clones prevents inflated footprint numbers and false warnings.",
        })
    return uncertainties


def _build_report(ctx: _AuditContext) -> dict[str, Any]:
    """Sort findings and recommendations, count severities, and assemble the JSON-serializable report."""
    sev_order = {"CRITICAL": 0, "WARN": 1, "INFO": 2, "PASS": 3}
    ctx.findings.sort(key=lambda x: (sev_order.get(x.severity, 9), x.id))
    prio_order = {"High": 0, "Medium": 1, "Low": 2}
    rec_list = sorted(ctx.recs.values(), key=lambda r: (prio_order.get(r.priority, 9), r.action_id))

    counts = {
        "CRITICAL": sum(1 for f in ctx.findings if f.severity == "CRITICAL"),
        "WARN": sum(1 for f in ctx.findings if f.severity == "WARN"),
        "INFO": sum(1 for f in ctx.findings if f.severity == "INFO"),
        "PASS": sum(1 for f in ctx.findings if f.severity == "PASS"),
    }

    uncertainties = _collect_uncertainties(ctx)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_name": ctx.root.name,
        "include_ancestors": ctx.include_ancestors,
        "intake": {
            "models": ctx.models_norm,
            "effort": ctx.effort_norm,
        },
        "setup_recommendation": {
            "code": ctx.setup_code,
            "label": ctx.setup_label,
            "summary": ctx.setup_summary,
        },
        "summary": {
            "repo_count": len(ctx.repos),
            "is_multi_repo": ctx.is_multi_repo,
            "public_repo_count": sum(1 for r in ctx.repos if r.is_public),
            "memory_file_count": len(ctx.files),
            "always_loaded_file_count": len(ctx.always_loaded_files),
            "current_facts_file_count": len(ctx.current_facts_files),
            "archive_file_count": len(ctx.archive_files),
            "always_loaded_bytes": ctx.always_loaded_bytes,
            "always_loaded_lines": ctx.always_loaded_lines,
            "always_loaded_tokens_est": ctx.always_loaded_tokens,
            "total_memory_bytes": ctx.total_bytes,
            "total_memory_lines": ctx.total_lines,
            "total_memory_tokens_est": ctx.total_tokens,
            "ancestor_file_count": len(ctx.ancestors),
            "ancestor_bytes": ctx.ancestor_bytes,
            "mcp_config_count": len(ctx.mcp_configs),
            "memory_mcp_servers": ctx.all_mem_servers,
            "skipped_secret_paths": ctx.skipped_secret_paths,
            "finding_counts": counts,
        },
        "glossary": [{"term": t, "definition": d} for t, d in GLOSSARY],
        "repos": [asdict(r) for r in ctx.repos],
        "files": [
            {
                "rel_path": f.rel_path,
                "role": f.role,
                "role_label": ROLE_LABELS.get(f.role, f.role),
                "bytes": f.bytes,
                "lines": f.lines,
                "tokens_est": f.tokens_est,
                "repo": f.repo,
                "is_public_repo": f.is_public_repo,
                "heading_count": f.heading_count,
                "max_section_chars": f.max_section_chars,
            }
            for f in sorted(ctx.files, key=lambda x: (-x.bytes, x.rel_path))
        ],
        "ancestors": [
            {
                "rel_path": a.rel_path,
                "bytes": a.bytes,
                "lines": a.lines,
                "tokens_est": a.tokens_est,
            }
            for a in ctx.ancestors
        ],
        "mcp_configs": ctx.mcp_configs,
        "uncertainties": uncertainties,
        "findings": [asdict(f) for f in ctx.findings],
        "recommendations": [asdict(r) for r in rec_list],
    }


def audit_workspace(
    target_path: Path,
    *,
    models: list[str] | None = None,
    effort: str = "medium",
    include_ancestors: bool = False,
    max_depth: int = 4,
) -> dict[str, Any]:
    """Read-only audit of a workspace's AI memory files; returns the JSON-serializable report."""
    ctx = _gather_workspace(
        target_path, models=models, effort=effort, include_ancestors=include_ancestors, max_depth=max_depth
    )
    _check_size_crossover(ctx)              # CATEGORY 1: Workspace Size & The 15 KB Crossover
    _check_size_ancestors_and_facts(ctx)
    _check_privacy(ctx)                     # CATEGORY 2: Public/Private Isolation & Secret Safety
    _check_hygiene(ctx)                     # CATEGORY 3: File Hygiene & Reliability Risks
    _check_tool_setup(ctx)                  # CATEGORY 4: Tool & Memory-Server Setup (MCP)
    _check_model_cost(ctx)                  # CATEGORY 5: Model Cost & Thinking-Effort Fit
    return _build_report(ctx)


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    fc = s["finding_counts"]
    rec_meta = report["setup_recommendation"]
    lines: list[str] = [
        f"# Workspace Memory Audit — `{report['target_name']}`",
        "",
        f"**Setup Recommendation:** **{rec_meta['label']}** — {rec_meta['summary']}  ",
        f"**Check Results:** {fc['CRITICAL']} Critical · {fc['WARN']} Warning · {fc['PASS']} Pass · {fc['INFO']} Info  ",
        (
            f"**Memory Footprint:** {s['total_memory_bytes'] / 1024:.1f} KB "
            f"(~{s['total_memory_tokens_est']:,} tokens) across {s['memory_file_count']} file(s) "
            f"in {max(1, s['repo_count'])} repo(s) "
            f"| Always-Loaded: {s['always_loaded_bytes'] / 1024:.1f} KB ({s['always_loaded_lines']} lines)"
        ),
    ]
    intake = report["intake"]
    if intake["models"]:
        lines.append(f"**Your Setup:** models `{', '.join(intake['models'])}` · thinking effort `{intake['effort']}`")
    if not report["include_ancestors"]:
        lines.append("*Scope: scanned only this folder and its subfolders (pass `--include-ancestors` to also check parent or global `~/.claude` / `~/.agents` files).*")
    lines.append("")

    if report["files"]:
        lines.append("## 1. Discovered Instruction & Memory Files")
        lines.append("")
        lines.append("| File | Role | Size | Lines | Est. Tokens | Repo |")
        lines.append("|---|---|---:|---:|---:|---|")
        for f in report["files"][:25]:
            pub_tag = " *(public)*" if f["is_public_repo"] else ""
            lines.append(
                f"| `{f['rel_path']}` | {f['role_label']} | {f['bytes'] / 1024:.1f} KB | "
                f"{f['lines']:,} | {f['tokens_est']:,} | `{f['repo']}`{pub_tag} |"
            )
        if len(report["files"]) > 25:
            lines.append(f"| *... {len(report['files']) - 25} more file(s)* | | | | | |")
        lines.append("")

    lines.append("## 2. What We Found")
    lines.append("")
    for f in report["findings"]:
        lines.append(f"- **[{f['severity']}] `{f['id']}` — {f['title']}**")
        lines.append(f"  - {f['detail']}")
        lines.append(f"  - *Why it matters:* {f['why_it_matters']}")
        if f["files"]:
            shown = ", ".join(f"`{x}`" for x in f["files"][:6])
            extra = f" (+{len(f['files']) - 6} more)" if len(f["files"]) > 6 else ""
            lines.append(f"  - *Files:* {shown}{extra}")
    lines.append("")

    lines.append("## 3. Suggested Improvements (Pick What You Want Applied)")
    lines.append("")
    if not report["recommendations"]:
        lines.append("Everything looks healthy right now. Keep Always-Loaded instruction files under 200 lines and re-run this check once your workspace notes grow past ~15 KB or span multiple repos.")
    else:
        for idx, rec in enumerate(report["recommendations"], start=1):
            lines.append(f"### {idx}. [{rec['priority']} priority] {rec['title']}")
            lines.append(f"*{rec['rationale']}*")
            for step in rec["concrete_steps"]:
                lines.append(f"- {step}")
            if rec["target_files"]:
                lines.append("- **Target files:** " + ", ".join(f"`{x}`" for x in rec["target_files"][:8]))
            lines.append("")

    lines.append("## 4. Key Terms Used in This Report")
    lines.append("")
    for item in report["glossary"]:
        lines.append(f"- **{item['term']}:** {item['definition']}")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_html(report: dict[str, Any]) -> str:
    """Render a compact, plain-English HTML scorecard using theme CSS variables."""
    esc = html_lib.escape
    s = report["summary"]
    fc = s["finding_counts"]
    rec_meta = report["setup_recommendation"]
    code = rec_meta["code"]
    rec_color = {
        "keep_simple_markdown": "var(--success)",
        "trim_and_split": "var(--warning)",
        "ready_for_search_index": "var(--primary)",
    }.get(code, "var(--primary)")

    kb = s["total_memory_bytes"] / 1024.0
    if kb <= 15.0:
        marker_x = 16.0 + (kb / 15.0) * 194.0
    elif kb <= 50.0:
        marker_x = 210.0 + ((kb - 15.0) / 35.0) * 210.0
    else:
        marker_x = 420.0 + min(1.0, (kb - 50.0) / 200.0) * 224.0

    gauge_svg = f"""<svg viewBox="0 0 660 88" height="88" role="img" aria-label="Workspace size recommendation gauge">
  <rect x="16" y="34" width="194" height="18" rx="4" fill="var(--success)" fill-opacity="0.28" stroke="var(--success)"/>
  <rect x="210" y="34" width="210" height="18" fill="var(--warning)" fill-opacity="0.28" stroke="var(--warning)"/>
  <rect x="420" y="34" width="224" height="18" rx="4" fill="var(--primary)" fill-opacity="0.28" stroke="var(--primary)"/>
  <text x="113" y="46" font-size="10" font-weight="650" text-anchor="middle" fill="var(--foreground)">Keep Simple Markdown (&lt;15 KB)</text>
  <text x="315" y="46" font-size="10" font-weight="650" text-anchor="middle" fill="var(--foreground)">Trim &amp; Split (15–50 KB)</text>
  <text x="532" y="46" font-size="10" font-weight="650" text-anchor="middle" fill="var(--foreground)">Local Search Index (&gt;50 KB)</text>
  <line x1="210" y1="28" x2="210" y2="62" stroke="var(--warning)" stroke-dasharray="3 2"/>
  <line x1="420" y1="28" x2="420" y2="62" stroke="var(--primary)" stroke-dasharray="3 2"/>
  <text x="210" y="75" font-size="10" text-anchor="middle" fill="var(--muted-foreground)" font-family="var(--font-mono)">15 KB</text>
  <text x="420" y="75" font-size="10" text-anchor="middle" fill="var(--muted-foreground)" font-family="var(--font-mono)">50 KB</text>
  <polygon points="{marker_x:.1f},32 {marker_x-6:.1f},20 {marker_x+6:.1f},20" fill="{rec_color}"/>
  <text x="{min(590, max(70, marker_x)):.1f}" y="14" font-size="10.5" font-weight="700" text-anchor="middle" fill="{rec_color}" font-family="var(--font-mono)">This workspace: {kb:.1f} KB</text>
</svg>"""

    file_rows = []
    for f in report["files"][:15]:
        pub = " (public)" if f["is_public_repo"] else ""
        file_rows.append(
            f"<tr><td><code>{esc(f['rel_path'])}</code></td>"
            f"<td>{esc(f['role_label'])}</td>"
            f"<td class='num'>{f['bytes']/1024:.1f} KB</td>"
            f"<td class='num'>{f['lines']:,}</td>"
            f"<td class='num'>{f['tokens_est']:,}</td>"
            f"<td><code>{esc(f['repo'])}</code>{esc(pub)}</td></tr>"
        )
    if len(report["files"]) > 15:
        file_rows.append(
            f"<tr><td colspan='6' class='muted'>... plus {len(report['files']) - 15} additional smaller file(s)</td></tr>"
        )

    finding_cards = []
    for f in report["findings"]:
        sev_cls = f["severity"].lower()
        files_html = ""
        if f["files"]:
            chips = " ".join(f"<code>{esc(x)}</code>" for x in f["files"][:5])
            extra = f" <span class='muted'>+{len(f['files'])-5} more</span>" if len(f["files"]) > 5 else ""
            files_html = f"<div class='f-files'>{chips}{extra}</div>"
        finding_cards.append(
            f"<div class='finding {sev_cls}'>"
            f"<div class='f-head'><span class='badge {sev_cls}'>{esc(f['severity'])}</span>"
            f"<span class='f-id'>{esc(f['id'])}</span><strong>{esc(f['title'])}</strong></div>"
            f"<p>{esc(f['detail'])}</p>"
            f"<p class='ev'><strong>Why it matters:</strong> {esc(f['why_it_matters'])}</p>"
            f"{files_html}</div>"
        )

    rec_cards = []
    for idx, r in enumerate(report["recommendations"], start=1):
        steps_html = "".join(f"<li>{esc(st)}</li>" for st in r["concrete_steps"])
        prio_cls = "critical" if r["priority"] == "High" else ("warn" if r["priority"] == "Medium" else "info")
        rec_cards.append(
            f"<div class='rec'>"
            f"<div class='r-head'><span class='badge {prio_cls}'>{esc(r['priority'])} priority</span>"
            f"<strong>{idx}. {esc(r['title'])}</strong></div>"
            f"<p class='muted'>{esc(r['rationale'])}</p>"
            f"<ul>{steps_html}</ul></div>"
        )

    glossary_rows = "".join(
        f"<div class='g-item'><strong>{esc(g['term'])}:</strong> <span class='muted'>{esc(g['definition'])}</span></div>"
        for g in report["glossary"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Workspace Memory Audit — {esc(report['target_name'])}</title>
<style>
:root {{
  --foreground: #e6e8ec; --muted-foreground: #9ca3af; --card: #161922; --secondary: #1e222e;
  --border: #2a3040; --primary: #60a5fa; --success: #34d399; --warning: #fbbf24; --destructive: #f87171;
  --code-background: #1a1f2c; --radius: 10px;
  --font-sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}}
@media (prefers-color-scheme: light) {{
  :root {{
    --foreground: #141821; --muted-foreground: #525b6c; --card: #f6f7fa; --secondary: #eef0f5;
    --border: #d8dde7; --primary: #2563eb; --success: #059669; --warning: #d97706; --destructive: #dc2626;
    --code-background: #f1f3f8;
  }}
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: transparent; color: var(--foreground); font-family: var(--font-sans); font-size: 14.5px; line-height: 1.58; }}
.wrap {{ max-width: 712px; margin: 0 auto; padding: 4px 0 20px 0; }}
.kicker {{ font-family: var(--font-mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--primary); font-weight: 700; }}
h1 {{ font-size: 22px; margin: 4px 0 6px 0; line-height: 1.25; }}
.sub {{ margin: 0 0 12px 0; color: var(--muted-foreground); font-size: 13.5px; }}
h2 {{ font-size: 16px; margin: 22px 0 10px 0; padding-top: 8px; border-top: 1px solid var(--border); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 14px 0; }}
@media (max-width: 560px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 11px 12px; }}
.kpi-v {{ font-size: 18px; font-weight: 760; line-height: 1.2; }}
.kpi-l {{ font-size: 11px; color: var(--muted-foreground); margin-top: 2px; }}
.box {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 16px; margin: 14px 0; }}
.box svg {{ width: 100%; display: block; }}
.table-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: var(--radius); background: var(--card); }}
table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
th, td {{ padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left; }}
th {{ background: var(--secondary); font-family: var(--font-mono); font-size: 10.5px; color: var(--muted-foreground); }}
tr:last-child td {{ border-bottom: none; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
code {{ font-family: var(--font-mono); font-size: 11.5px; background: var(--code-background); padding: 1px 4px; border-radius: 4px; border: 1px solid var(--border); }}
.finding, .rec {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; margin: 10px 0; }}
.finding.critical {{ border-left: 3px solid var(--destructive); }}
.finding.warn {{ border-left: 3px solid var(--warning); }}
.finding.pass {{ border-left: 3px solid var(--success); }}
.finding.info {{ border-left: 3px solid var(--primary); }}
.f-head, .r-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 7px; margin-bottom: 6px; }}
.badge {{ font-family: var(--font-mono); font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 5px; background: var(--secondary); }}
.badge.critical {{ color: var(--destructive); border: 1px solid var(--destructive); }}
.badge.warn {{ color: var(--warning); border: 1px solid var(--warning); }}
.badge.pass {{ color: var(--success); border: 1px solid var(--success); }}
.badge.info {{ color: var(--primary); border: 1px solid var(--primary); }}
.f-id {{ font-family: var(--font-mono); font-size: 11px; color: var(--muted-foreground); }}
.finding p, .rec p {{ margin: 0 0 6px 0; font-size: 13.5px; }}
.ev {{ font-size: 12px !important; color: var(--muted-foreground); }}
.f-files {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; align-items: center; }}
.muted {{ color: var(--muted-foreground); }}
ul {{ margin: 6px 0 0 0; padding-left: 18px; font-size: 13px; }}
li {{ margin-bottom: 4px; }}
.g-item {{ font-size: 12.5px; margin-bottom: 7px; line-height: 1.5; }}
.g-item:last-child {{ margin-bottom: 0; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kicker">Workspace Memory Audit · Read-Only Evaluation</div>
  <h1>{esc(report['target_name'])} — <span style="color:{rec_color}">{esc(rec_meta['label'])}</span></h1>
  <p class="sub">{esc(rec_meta['summary'])}</p>
  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-v">{s['total_memory_bytes']/1024:.1f} KB</div><div class="kpi-l">Total Notes ({s['memory_file_count']} files)</div></div>
    <div class="kpi"><div class="kpi-v">{s['always_loaded_bytes']/1024:.1f} KB</div><div class="kpi-l">Always-Loaded ({s['always_loaded_lines']} lines)</div></div>
    <div class="kpi"><div class="kpi-v" style="color:var(--destructive)">{fc['CRITICAL']} Crit / {fc['WARN']} Warn</div><div class="kpi-l">{fc['PASS']} Pass · {fc['INFO']} Info</div></div>
    <div class="kpi"><div class="kpi-v">{max(1, s['repo_count'])} Repo(s)</div><div class="kpi-l">{s['public_repo_count']} public detected</div></div>
  </div>
  <div class="box">{gauge_svg}</div>
  {f"<h2>Discovered Instruction &amp; Memory Files</h2><div class='table-wrap'><table><thead><tr><th>File</th><th>Role</th><th class='num'>Size</th><th class='num'>Lines</th><th class='num'>Est. Tokens</th><th>Repo</th></tr></thead><tbody>{''.join(file_rows)}</tbody></table></div>" if file_rows else ""}
  <h2>What We Found</h2>
  {''.join(finding_cards)}
  <h2>Suggested Improvements</h2>
  {''.join(rec_cards) if rec_cards else "<div class='box'>Everything looks healthy — stay on simple Markdown.</div>"}
  <h2>Key Terms Used in This Report</h2>
  <div class="box">{glossary_rows}</div>
</div>
</body>
</html>"""


def list_scope_candidates(start_path: Path, max_children: int = 3) -> dict[str, Any]:
    """Quick, read-only discovery of concrete folder candidates for the opening scope question card."""
    cwd = start_path.resolve()
    if not cwd.exists() or not cwd.is_dir():
        raise FileNotFoundError(f"Target path is not an existing directory: {cwd}")

    candidates: list[dict[str, Any]] = []
    seen: set[Path] = set()

    def _add(p: Path, label: str, kind: str, recommended: bool = False) -> None:
        rp = p.resolve()
        if rp in seen:
            return
        seen.add(rp)
        candidates.append({
            "path": str(rp),
            "name": rp.name or str(rp),
            "label": label,
            "kind": kind,
            "recommended": recommended,
        })

    # Check if cwd itself is inside a git repo or is a multi-repo root
    is_cwd_repo = (cwd / ".git").exists()
    child_repos = [r for r in discover_repos(cwd, max_depth=2) if r.rel_path != "."]

    if is_cwd_repo:
        _add(cwd, f"{cwd.name} (this repository)", "current_repo", recommended=True)
    elif child_repos:
        _add(
            cwd,
            f"{cwd.name} (entire multi-repo workspace — {len(child_repos)} repo(s))",
            "multi_repo_workspace",
            recommended=True,
        )
    else:
        _add(cwd, f"{cwd.name} (current folder)", "current_dir", recommended=True)

    # Walk upward for an enclosing git repo or workspace root with instruction files
    cur = cwd.parent
    for _ in range(3):
        if cur == cur.parent:
            break
        if (cur / ".git").exists() and not is_cwd_repo:
            _add(cur, f"{cur.name} (enclosing git repository)", "enclosing_repo")
            break
        if any((cur / fn).is_file() for fn in ("CLAUDE.md", "AGENTS.md", "MEMORY.md", "CONTEXT.md")):
            _add(cur, f"{cur.name} (parent workspace with shared instructions)", "parent_workspace")
            break
        cur = cur.parent

    # Surface top child repos that actually contain instruction/memory files (bounded for clean question cards)
    scored_children: list[tuple[int, int, Path, str]] = []
    for r in child_repos:
        rpath = (cwd / r.rel_path).resolve()
        if is_blocked_secret_path(rpath):
            continue
        mem_bytes = 0
        mem_count = 0
        for fn in ("CLAUDE.md", "AGENTS.md", "MEMORY.md", "CONTEXT.md", "STATE.md", "DECISIONS.md"):
            fp = rpath / fn
            if fp.is_file() and not is_blocked_secret_path(fp):
                try:
                    mem_bytes += fp.stat().st_size
                    mem_count += 1
                except OSError:
                    pass
        if mem_count > 0:
            scored_children.append((mem_bytes, mem_count, rpath, r.rel_path))
    scored_children.sort(key=lambda item: (-item[0], item[3]))
    for mem_bytes, mem_count, rpath, rel_str in scored_children[:max_children]:
        _add(
            rpath,
            f"{rel_str} (single repo — {mem_count} note file(s), {mem_bytes / 1024:.1f} KB)",
            "child_repo",
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "cwd": str(cwd),
        "candidates": candidates,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audit_workspace",
        description="Read-only workspace memory auditor for AI coding tools (plain-English report + JSON + optional HTML).",
    )
    p.add_argument("path", nargs="?", default=".", help="Workspace or repository directory to audit (default: .)")
    p.add_argument(
        "--list-candidates",
        action="store_true",
        help="List concrete folder candidates (JSON) for confirming audit scope before scanning",
    )
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON to stdout")
    p.add_argument("--html-out", default="", help="Optional path to export a standalone visual HTML scorecard")
    p.add_argument(
        "--models",
        default="",
        help="Comma-separated primary models (e.g. claude-opus,claude-sonnet,gemini-neon,haiku)",
    )
    p.add_argument("--effort", choices=("medium", "high"), default="medium", help="Typical AI thinking effort")
    p.add_argument(
        "--include-ancestors",
        action="store_true",
        help="Opt-in: also scan parent-directory and global ~/.claude / ~/.agents instruction files",
    )
    p.add_argument("--max-depth", type=int, default=4, help="Maximum directory walk depth (default: 4)")
    p.add_argument(
        "--strict-exit",
        action="store_true",
        help="CI mode: exit 2 on CRITICAL findings, 1 on WARN findings, 0 otherwise",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.list_candidates:
        try:
            payload = list_scope_candidates(Path(args.path))
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(payload, indent=2))
        return 0
    try:
        report = audit_workspace(
            Path(args.path),
            models=normalize_models(args.models),
            effort=args.effort,
            include_ancestors=args.include_ancestors,
            max_depth=max(1, args.max_depth),
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.html_out:
        out_p = Path(args.html_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_html(report), encoding="utf-8")

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report), end="")

    if args.strict_exit:
        fc = report["summary"]["finding_counts"]
        if fc["CRITICAL"] > 0:
            return 2
        if fc["WARN"] > 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
