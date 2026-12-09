# `memory-audit` — Plain-English AI Workspace Memory Evaluator

Check whether your coding agent's memory setup (`CLAUDE.md`, `AGENTS.md`, `MEMORY.md`, `CONTEXT.md`, `.cursorrules`, Copilot instructions, memory archives, and MCP tool configs) is helping or silently slowing you down—then get clear, plain-English recommendations and opt-in fixes.

## Key Terms

- **Always-Loaded Instructions:** Files your AI coding tool reads automatically on every turn (`CLAUDE.md`, `AGENTS.md`, `MEMORY.md`, `CONTEXT.md`, `.cursorrules`).
- **Current Facts (`STATE.md`):** One short file (~500 tokens max) holding live settings that change over time (deploy targets, ports, active rules).
- **Reference Archive:** Longer design docs, past decisions (`DECISIONS.md`), and history stored outside always-loaded files and searched only when needed.
- **15 KB Crossover:** Below ~15 KB of notes, plain Markdown is faster and cheaper than adding a memory server. Above ~50 KB or across multiple repos, a local search index wins.
- **Prompt-Cache Write Cost:** Claude charges `2x` normal input price to cache new context for 1 hour (64–72% of total spend in our study), so every extra kilobyte returned by a tool adds double cost on the next turn. Gemini charges no cache-write surcharge.
- **Local Search Index (Hybrid Search):** A fast, private local database combining keyword search and meaning-based (vector) search over heading-sized chunks—zero extra cloud LLM calls.

## Why This Exists (2,244 Live Runs Across Claude & Gemini)

1. **Don't over-engineer small projects:** Below ~15 KB, calling a memory server slowed Claude Opus, Claude Sonnet, and Gemini Neon down by **26–27%** and increased cost **30–46%**.
2. **Do index large multi-repo archives:** On an 8.8 MB multi-repo archive, a tuned local search index was faster on **22 of 22 tasks (−19.5% wall time)**, cut cost **−15.9%**, and eliminated missed lookups on Claude Opus.
3. **High thinking effort makes clean search pay off more:** At `effort = high`, clean local search cut wait time **−21.8%** (23 of 24 wins) and cut Opus thinking tokens in half (**−52.7%**).

## Quick Start

### Option 1 — Install as an AI Coding Skill (Zero Dependencies, Python 3.10+ stdlib only)

Copy `skills/memory-audit/` into your tool's skills folder:
- **Claude Code:** `~/.claude/skills/memory-audit/` (or `<repo>/.claude/skills/memory-audit/`)
- **Codex / Antigravity / Cursor / Pi:** `~/.agents/skills/memory-audit/` (or `<repo>/.agents/skills/memory-audit/`)

Then ask your AI assistant:
> "Run `memory-audit` on this workspace and show me what to improve."

The skill starts with a **question card** offering concrete folder candidates so you confirm the exact scope first, runs the read-only local scanner, asks one quick clarification round for anything uncertain (models, thinking effort, repo visibility, or tool preferences), presents a tailored plain-English list of recommendations, and finishes with a clear **3-option question (with a recommended choice)** before touching any file.

### Option 2 — Standalone Terminal Tool (No AI Agent or `memd` Install Needed)

```bash
# Plain-English Markdown report (scans only the target folder)
python3 skills/memory-audit/scripts/audit_workspace.py /path/to/workspace \
  --models claude-opus,claude-sonnet \
  --effort high

# Machine-readable JSON output
python3 skills/memory-audit/scripts/audit_workspace.py /path/to/workspace --json

# Export a visual HTML scorecard
python3 skills/memory-audit/scripts/audit_workspace.py /path/to/workspace \
  --html-out /tmp/memory-audit.html

# Opt-in: also inspect parent folders and global ~/.claude / ~/.agents files
python3 skills/memory-audit/scripts/audit_workspace.py /path/to/workspace --include-ancestors

# CI check mode (exit 2 on Critical, 1 on Warning, 0 on Pass)
python3 skills/memory-audit/scripts/audit_workspace.py /path/to/workspace --strict-exit
```

### Option 3 — Via `memd` CLI

```bash
mem audit /path/to/workspace --models claude-opus,gemini-neon --effort high
```

## Safety Guarantees

- **Read-only audit:** `audit_workspace.py` never edits your workspace (HTML export writes only to the explicit `--html-out` path you pass).
- **Secrets and vaults stay untouched:** `.env`, `*.pem`, `*.key`, `*credentials*`, `*secret*`, `auth.json`, `.tokens/`, `.secrets/`, and private vault folders are skipped completely. Accidental credentials inside Markdown report only `(file, line, type)`—never the raw secret.
- **No surprise reads outside your folder:** Parent and global config files are ignored unless you pass `--include-ancestors`.
- **Backup before any edit:** `scripts/safe_backup.py` backs up untracked or non-git files to `.memory-audit-backup/<timestamp>/` before any approved rewrite.
