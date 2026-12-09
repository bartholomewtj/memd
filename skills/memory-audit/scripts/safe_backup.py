#!/usr/bin/env python3
"""Zero-dependency non-destructive backup helper for Stage-3 memory-audit remediations.

Copies user-approved target files into <workspace>/.memory-audit-backup/<YYYYMMDD-HHMMSS>/
preserving relative paths before any rewrite. Strictly refuses blocked secret/vault paths.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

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


def is_blocked(path: Path) -> bool:
    if ALLOWED_TEMPLATE_RE.search(path.name):
        return False
    s = str(path)
    return any(p.search(s) for p in BLOCKED_PATH_PATTERNS)


def backup_files(workspace: Path, rel_files: list[str]) -> dict[str, object]:
    root = workspace.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Workspace is not a directory: {root}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    dest_root = root / ".memory-audit-backup" / ts
    backed_up: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []

    for rel in rel_files:
        src = (root / rel).resolve()
        try:
            rel_norm = src.relative_to(root)
        except ValueError:
            skipped.append({"path": rel, "reason": "outside_workspace"})
            continue
        if is_blocked(src):
            skipped.append({"path": rel_norm.as_posix(), "reason": "blocked_secret_path"})
            continue
        if not src.is_file():
            skipped.append({"path": rel_norm.as_posix(), "reason": "not_found"})
            continue
        dst = dest_root / rel_norm
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        backed_up.append({
            "source": rel_norm.as_posix(),
            "backup": dst.relative_to(root).as_posix(),
        })

    return {
        "backup_dir": dest_root.relative_to(root).as_posix() if backed_up else None,
        "backed_up": backed_up,
        "skipped": skipped,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Create a timestamped non-destructive backup before editing memory files.")
    p.add_argument("--workspace", default=".", help="Workspace root directory (default: .)")
    p.add_argument("files", nargs="+", help="Relative paths inside workspace to back up")
    args = p.parse_args(argv)
    try:
        res = backup_files(Path(args.workspace), args.files)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
