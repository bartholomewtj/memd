---
name: memory-audit
description: Evaluate any repository or multi-repo workspace's AI memory setup (CLAUDE.md, AGENTS.md, MEMORY.md, CONTEXT.md, Cursor rules, and MCP tool configs) in plain English, clarify any workspace uncertainties with the user, present a tailored list of recommendations, and finish with a 3-option decision question with a clear recommendation before applying any edits. Use when a user asks to audit, clean up, speed up, or cut costs for their AI coding notes, or wants to decide between simple Markdown files and a local search index.
---

# Memory Audit — Plain-English AI Workspace Memory Evaluator

Evaluate a workspace read-only with a zero-dependency local scanner grounded in a 2,244-run empirical study across Claude and Gemini coding agents, clarify anything uncertain with the user first, present a tailored plain-English list of recommendations, and **always finish the audit with a 3-option question and a clear recommendation** before touching any file.

## Key Terms (Use Consistently With the User)

- **Always-Loaded Instructions:** Files your AI coding tool reads automatically on every turn (`CLAUDE.md`, `AGENTS.md`, `MEMORY.md`, `CONTEXT.md`, `.cursorrules`, Copilot instructions). Every extra kilobyte here is re-sent repeatedly.
- **Current Facts (`STATE.md`):** One short file (~500 tokens max) holding live operational settings that change over time (deploy targets, ports, active rules).
- **Reference Archive:** Long design docs, past decisions (`DECISIONS.md`), and history stored outside always-loaded files and read only when needed.
- **15 KB Crossover:** Below ~15 KB of notes, plain Markdown is faster and cheaper than adding a memory server. Above ~50 KB or across multiple repos, a local search index wins.
- **Prompt-Cache Write Cost:** Some providers (notably Claude at `2x` normal input price for 1-hour prompt caching) charge extra whenever new text or large tool outputs enter context.
- **Local Search Index (Hybrid Search):** A lightweight local database combining keyword search and meaning-based (vector) search over heading-sized chunks—fast, private, and requiring zero extra cloud LLM calls.

## Hard Safety Rules (Never Break These)

1. **Strict secret & private-vault exclusion:** Never read, print, copy, or back up `.env`, `*.env`, `*.pem`, `*.key`, `*credentials*`, `*secret*`, `auth.json`, `.tokens/`, `.secrets/`, or personal vault folders. If the scanner spots an accidental credential inside a Markdown file, report only the file, line number, and credential type—never echo the raw secret.
2. **Read-only first, backup before editing:** Never modify disk during scanning or clarification. Before applying any approved edit in Stage 4, if the workspace is not a clean tracked Git repo—or any target file is untracked/ignored—run `scripts/safe_backup.py --workspace "<target>" <files...>` first.
3. **Zero-loss fact check:** Before trimming or splitting any memory file, show a short **What Moved Where** table (kept in Always-Loaded vs. moved to `STATE.md` / `DECISIONS.md` vs. removed as duplicate/outdated) so nothing is silently lost.
4. **Explicit approval only; never auto-commit or push:** Apply only what the user explicitly approves.

---

## Stage 0 — Confirm Audit Scope via Question Card (Always Start Here)

Before running the full audit, discover concrete folder candidates around the current working directory (read-only):

```bash
python3 <skill-dir>/scripts/audit_workspace.py "." --list-candidates
```

Then **present a question card** (`ask_question` / `AskUserQuestion`, or a clean numbered list if the host has no card UI) asking the user to **confirm which folder to audit** from the discovered candidates (putting the recommended folder first prefixed with `(Recommended)`—note that the question card automatically adds an "Other" option if they want a different path):

- Example options built from `--list-candidates`:
  - `(Recommended) <current-repo or workspace-root> (<brief role & repo count>)`
  - `<parent-workspace or specific child repo #1>`
  - `<specific child repo #2>`
  - `<current folder> + parent/global ~/.claude & ~/.agents files (--include-ancestors)`

*(Skip Stage 0 only if the user already gave an exact target path and explicitly asked not to be prompted.)*

---

## Stage 1 — Initial Read-Only Scan & Clarify Anything Uncertain

### 1.1 Run the Local Zero-Dependency Scanner on the Confirmed Folder
Run the bundled Python stdlib script strictly inside the confirmed `<target-path>` to gather exact facts (bytes, lines, repos, files, MCP configs, and detected `uncertainties`):

```bash
python3 <skill-dir>/scripts/audit_workspace.py "<target-path>" --json
```

*(If `memd` is installed, `mem audit "<target-path>" --json` runs the exact same scanner. Pass `--models` / `--effort` immediately if the user already stated them; pass `--include-ancestors` only if the user explicitly requested it.)*

### 1.2 Clarify Uncertainties With the User BEFORE Making Recommendations
Inspect `report["uncertainties"]` plus any workspace-specific ambiguities (do **not** jump straight to final recommendations while material questions remain unanswered). Ask the user **one concise clarification round** (use your harness's question card if available and <=4 questions, otherwise clean numbered questions) covering only what is actually uncertain:

- **Models & thinking effort** (if unknown): which models they mainly use (e.g., Claude Opus/Sonnet, Gemini, lightweight models, or a mix) and typical thinking effort (`medium` vs. `high`).
- **Scope & parent/global files** (if unclear): whether to include parent/global `~/.claude` / `~/.agents` files (`--include-ancestors`), and whether any nested benchmark/vendor/clone folders should be excluded.
- **Public vs. private visibility** (if public-looking or mixed repos exist): confirm which repos are truly public open-source vs. private.
- **Tool preference** (only if `>50 KB` or multi-repo, or if an MCP server was detected on a `<15 KB` repo): whether they prefer plain Markdown only (zero background services) vs. a local search index (such as `memd`), or whether an existing memory server spans other repos.

If the user's answers change `--models`, `--effort`, or `--include-ancestors`, re-run `audit_workspace.py` with the clarified flags before moving to Stage 2.

---

## Stage 2 — Findings & Tailored List of Recommendations (Post-Clarification)

Once all uncertainties are clarified, present a clear, plain-English evaluation grounded in `references/evidence-rubric.md`:

1. **Setup Summary:** Setup Recommendation (`Keep Simple Markdown`, `Trim & Split Files First`, or `Ready for a Local Search Index`), memory footprint (total KB, always-loaded KB/lines, repo count), and key check results (`Critical` / `Warning` / `Pass`) with plain-English *Why it matters* notes and the **Key Terms** list.
   - *(Optional visual scorecard: inside an HTML-capable host such as T3 Code, you may pass `--html-out <temp-path>` outside the user's repo and render it inline via `html_preview` → `html_render`. In terminal harnesses, keep it clean Markdown.)*
2. **Prioritized Numbered List of Recommendations:** Present a concrete, numbered list tailored to the user's clarified answers, drawn only from the applicable playbooks in `references/remediation-playbooks.md`:
   - `trim_always_loaded` — Trim Always-Loaded files under 200 lines and split live facts (`STATE.md`) from history (`DECISIONS.md` / archive).
   - `isolate_public_repos` — Separate private notes from public repos, remove secrets, and clean personal paths/internal IPs.
   - `add_cost_rules` — Add model-calibrated rules (Claude `2x` cache-write batching & SQL row/text caps, high-effort orientation, or removing tiny-repo MCP overhead).
   - `clean_notes` — Remove copied external messages/prompt injections, clarify outdated policy reversals with `Supersedes:` links, and add `##` headings to long walls of text.
   - `setup_search_index` — **Only** when the clarified workspace is `Ready for a Local Search Index` (`>50 KB` or multi-repo): Option A (local `memd` search index) or Option B (organized plain Markdown with zero background server).
   - Each recommendation must list: **Priority (`High` / `Medium` / `Low`)**, **Affected files**, **Exact proposed change**, and **Why it helps**.

> **Honesty rule:** If the clarified workspace is `Keep Simple Markdown` (`<15 KB`, single repo), explicitly state that plain Markdown is already faster and cheaper here and recommend *against* adding a memory server.

---

## Stage 3 — Finish With a 3-Option Question + Clear Recommendation

**Always end the audit report by asking the user one clear question with exactly 3 options and one explicitly marked `(Recommended)` choice** (use your harness's question card if available, putting the recommended option first with `(Recommended)`, or present 3 numbered options with the recommended choice clearly highlighted and a one-sentence reason why).

Tailor the 3 options directly to the workspace's clarified recommendation list—for example:

- **When actionable improvements exist:**
  1. **(Recommended) Apply the high-priority / core fixes** — preview diffs and a *What Moved Where* preservation table for the top priority items (e.g., privacy/secret fixes + trimming bloated Always-Loaded files), then apply on confirmation.
  2. **Apply the full recommendation list** — preview and implement all numbered recommendations (including structural cleanup and, if past the 50 KB / multi-repo threshold, setting up the chosen local search index or 3-file Markdown split).
  3. **Keep this read-only (no edits now)** — stop here with the audit findings and recommendation list, or let me reply with specific numbered items to tackle later.
- **When the workspace is already clean (`Keep Simple Markdown`, 0 critical / 0 warning):**
  1. **(Recommended) Keep your current simple Markdown setup as-is** — no changes needed until notes grow past ~15 KB or span multiple repos.
  2. **Add lightweight starter hygiene** — create/tighten a concise `STATE.md` / `DECISIONS.md` scaffold or short model cost rules (previewed first).
  3. **Check parent & global instruction files too** — re-run with `--include-ancestors` to verify global `~/.claude` / `~/.agents` files aren't adding hidden bloat.

Wait for the user's selection before modifying anything.

---

## Stage 4 — Apply Approved Changes & Verify (Only If Chosen)

If the user chooses an option that edits files:
1. Preview exact diffs and a **What Moved Where** preservation table for every modified or split file and get confirmation if not already approved.
2. If the workspace is not a clean Git repo (or any edited file is untracked/ignored), run:
   ```bash
   python3 <skill-dir>/scripts/safe_backup.py --workspace "<target-path>" <relative-file-paths...>
   ```
3. Apply only the approved changes using `references/remediation-playbooks.md` and `assets/` templates.
4. Re-run `scripts/audit_workspace.py "<target-path>"` (read-only) to confirm addressed findings now pass, and report the before/after delta.
5. Stop without committing or pushing; leave Git actions to the user.
