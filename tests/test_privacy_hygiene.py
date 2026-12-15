"""Automated privacy and local-path hygiene gate for CI.

Verifies that no hardcoded personal/local workspace paths or private workflow
markers are committed to tracked files. Generic ``STATE.md`` mentions inside
``skills/memory-audit/`` and documentation/audit code are legitimate public
content; only committed personal ``STATE.md`` / ``NEXT-SESSION.md`` /
``ARCHIVE.md`` files themselves are blocked.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # The workspace-root name is split so the export's own denylist does not flag this file.
    ("local-workspace-root-path", re.compile(r"C:[\\/]+" + "claude" + "OS", re.I)),
    ("local-win-users-path", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+", re.I)),
    ("local-projects-path", re.compile(r"(?<![A-Za-z0-9_])Projects\\+")),
    ("private-adws-dir", re.compile(r"(?<![A-Za-z0-9_])adws/", re.I)),
    ("private-next-session", re.compile(r"\bNEXT-SESSION\.md\b", re.I)),
    (
        "personal-email-domain",
        re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|outlook|hotmail|yahoo|icloud|protonmail)\.com", re.I),
    ),
]

_FORBIDDEN_TRACKED_FILENAMES = {"STATE.md", "NEXT-SESSION.md", "ARCHIVE.md"}
_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build", ".eggs"}


def _iter_tracked_files() -> list[Path]:
    """Return tracked files via ``git ls-files -z``, falling back to a repo walk."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
            check=True,
            capture_output=True,
        )
        rels = [p for p in proc.stdout.decode("utf-8", errors="surrogateescape").split("\x00") if p]
        return sorted(REPO_ROOT / rel for rel in rels)
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            p
            for p in REPO_ROOT.rglob("*")
            if p.is_file() and not any(part in _SKIP_DIRS for part in p.parts)
        )


def test_no_personal_paths_or_private_markers_in_tracked_files() -> None:
    self_path = Path(__file__).resolve()
    patterns = list(_FORBIDDEN_PATTERNS)

    extra_raw = os.environ.get("MEMD_PRIVACY_DENYLIST", "").strip()
    if extra_raw:
        for idx, term in enumerate(t.strip() for t in extra_raw.split(",") if t.strip()):
            patterns.append((f"env-denylist-{idx}", re.compile(re.escape(term), re.I)))

    findings: list[str] = []

    for path in _iter_tracked_files():
        if not path.is_file() or path.resolve() == self_path:
            continue

        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.name in _FORBIDDEN_TRACKED_FILENAMES:
            findings.append(f"{rel}: forbidden tracked personal/session file")
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in patterns:
                if rx.search(line):
                    findings.append(f"{rel}:{lineno} matched [{label}]: {line.strip()[:120]}")

    assert findings == [], "Privacy hygiene violations found:\n" + "\n".join(findings)
