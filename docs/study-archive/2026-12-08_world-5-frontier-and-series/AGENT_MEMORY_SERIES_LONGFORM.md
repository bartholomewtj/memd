# The Long Arc of Agent Memory: Five Worlds, One Self-Audit, and 2,244 Live Coding Trials

*How a simple question—"should coding agents use flat Markdown or a local hybrid database?"—turned into five escalating benchmarks, a surprising defeat, a six-defect adversarial self-audit, a frozen frontier generalization study across Gemini 4 Neon, Claude Opus 5.5, and Claude Sonnet 5.5, and a concrete engineering blueprint for daily work.*

---

If you code with AI agents every day, you already run a memory system—even if you don't call it one. It usually starts as a tidy `AGENTS.md`, `CLAUDE.md`, or `MEMORY.md` file listing your test commands, coding conventions, and three painful mistakes you never want the agent to repeat.

For the first few weeks, it works wonderfully. Then real life happens. Your workspace grows to four repositories. Architecture decisions get made in January and reversed in March. You paste in a postmortem, a release window, a quirk about an internal service, a snippet from an issue tracker. Six months later, your "simple" Markdown memory is a multi-megabyte archive scattered across dozens of files—and your agent is slower, pricier, and quietly inconsistent.

Most debates about coding-agent memory polarize into two camps: minimalists who insist *"just keep everything in Markdown and let frontier models grep it,"* and infrastructure builders who insist *"bolt on a vector database and neural reranker."* Both stories sound plausible. Neither had been stress-tested end-to-end across escalating archive sizes, honest hygiene baselines, multiple model vendors, reasoning-effort levels, and multi-session agent-authored drift.

So we built a five-world empirical series inside an isolated benchmark harness and ran **2,244 live agent runs with zero crashes or timeouts**—**1,740 pilot and ablation trials across Worlds 1–4** followed by **504 pre-registered confirmatory sessions in World 5** with our memory engine (`memd` v2.3) strictly frozen (`0` lines of retrieval code touched).

What emerged is neither a victory lap for vector search nor a defense of giant Markdown folders. It is a nuanced, quantitative map of **when flat files win, when local hybrid indexing dominates, why retrieval hygiene beats neural rerankers, how provider prompt-cache billing flips cost math across vendors, and what to change in your daily workflow tomorrow morning.**

---

## Act I · The Comforting Myth of `MEMORY.md` (Worlds 1–3, 900 Trials)

We started with the simplest question: *how badly do agents actually need persistent memory, and how quickly does flat Markdown break as noise grows?*

Across Worlds 1, 2, and 3, we evaluated five architectures head-to-head across three distinct model tiers (**Claude Haiku 5.5**, **GPT-6 Luna**, and **Claude Opus 5.5**, 20 tasks × 3 models = 60 trials per arm per world, 900 clean trials total; an initial 300-trial World 1 run with a transport bug was discarded prior to analysis):

- **`arm0` (No Memory):** Only live repository files, zero persistent notes.
- **`arm1` (Sharded Flat Markdown):** Human-readable `MEMORY.md` plus sharded sub-files growing from `0.95 MiB` (5 files, World 1) → `2.61 MiB` (8 files, World 2) → `3.02 MiB` (14 files, World 3).
- **`arm2` (Local Lexical Store):** SQLite FTS5 + structured L0 facts, zero vectors.
- **`arm3a` (Local Hybrid Store — `memd`):** SQLite WAL + dual FTS5 + local quantized `int8` dense vectors + L0 facts + scope/trust isolation.
- **`arm3b` (External Client-Side Reranker):** `memd` retrieval piped through an external reranking layer.

| World & Scale | No Memory (`arm0`) | Flat Markdown (`arm1`) | Lexical (`arm2`) | Ext. Reranker (`arm3b`) | Local Hybrid (`arm3a` v2.1) |
|---|---:|---:|---:|---:|---:|
| **World 1** (3,076 events · 0.95 MiB MD) | 6/60 (10.0%) | **60/60 (100.0%)** | 55/60 (91.7%) | 53/60 (88.3%)* | **60/60 (100.0%)** |
| **World 2** (10,076 events · 2.61 MiB MD) | 6/60 (10.0%) | 56/60 (93.3% · 2 leaks) | 55/60 (91.7%) | 58/60 (96.7%) | **60/60 (100.0%)** |
| **World 3** (15,534 events · 3.02 MiB MD · 450 confusers) | 3/60 (5.0%) | 48/60 (80.0% · 5H/5L) | 54/60 (90.0%) | 56/60 (93.3%) | **58/60 (96.7%)** |

*\*Code audit later revealed `arm3b` ran on the lexical-only backend in World 1; vector-backed contrasts are restricted to Worlds 2–3.*

Three clear lessons came out of those first 900 trials:

1. **Without persistent memory, agents fail catastrophically on cross-session work.** Even Claude Opus 5.5 passed only **10% in Worlds 1–2 and 5% in World 3** when forced to rely on repo files alone—it confidently shipped stale repository defaults whenever policy or cross-repo constraints lived outside the codebase.
2. **Lexical-only search (`arm2`) hurts conceptual paraphrase lookups.** FTS5 + structured facts stayed safe (zero security incidents) and hit 100% on Opus in World 3, but dropped 15 percentage points on Haiku (80% vs 95%) whenever a task phrased a policy using different words than the original ADR.
3. **External rerankers (`arm3b`) didn't earn their keep.** Once properly vector-backed in Worlds 2–3, external reranking still trailed tuned local hybrid retrieval (`56/60` vs `58/60` in World 3; task-clustered pass difference `p = 0.1797`) while adding **+11.8% geometric-mean cost** (`p = 0.0187`) and latency (`p = 0.00012`). Worse, an earlier informal offline cross-encoder probe turned out to have no committed script or log in the repo—so we threw its figures out entirely under strict verification rules.

At the end of World 3, it would have been easy to declare victory and publish a hype post claiming local hybrid memory crushed flat Markdown `96.7%` to `80.0%`. Fortunately, we tried to break it first.

---

## Act II · Hitting the Wall and the `+112 ms` Breakthrough (World 4, 720 Trials)

World 3 had already saturated near ceiling. To find where our own retrieval engine actually broke, we designed **World 4** with a pre-registered difficulty gate: baseline `memd` v2.1 had to score **≤80%** before any tuning was allowed.

Hardened World 4 packed **13,823 events**, **44 long engineering documents (5.5–6.5 KB each)**, **1,200 near-duplicate sibling confusers**, **320 noisy chat turns**, **115 structured L0 facts**, and **3,003 untrusted external records** into a `2.69 MiB` Markdown / SQLite testbed.

**And on the very first gate run, our hybrid engine lost—badly.**

- **Baseline `memd` v2.1 (`arm3a`):** **37/60 (61.7%)** — Haiku 35.0% (7/20), Luna 50.0% (10/20), Opus 100.0% (20/20); median wall `31.7s`; `8.38` memory calls; **`42.9 KiB`** retrieved per trial; Opus provider spend **`$6.36`**.
- **Sharded Flat Markdown (`arm1`):** **47/60 (78.3% raw; 47/57 = 82.5% valid 19 tasks)** — Haiku 78.9%, Luna 68.4%, Opus 100.0%.

Why did a local vector+FTS5 engine get beat by plain grep over Markdown? Four failure modes jumped off the trace logs:

1. **The 512-token truncation cliff:** `bge-small-en-v1.5` silently truncated 6 KB RFCs after the opening paragraphs. Any policy clause buried in Section 5 was invisible to dense search.
2. **Terse-revision vocabulary drift:** An original ADR described "regional hot-standby failover buckets"; a one-line revision superseded it with "switched to single-region cold archive." Queries using the old vocabulary matched the superseded doc, not the terse revision.
3. **Confuser flooding:** 1,200 templated regional records with nearly identical embeddings swamped top-k diversity, pushing the single real policy document off page one.
4. **Payload bloat & tool-loop thrashing:** Naive search + full-doc reads averaged **8.38 memory calls and 42.9 KiB per trial**—forcing agents into extra verification turns and exploding prompt-cache writes.

Over **8 disciplined iterations (480 ablation trials, 60 per iteration)**, we systematically fixed those four root causes without touching the model prompts or adding external neural models:

- **Iter 1:** Overlapping section-aware chunk embeddings (`900`-char chunks, `220`-char overlap), chunk-centered snippets, and **vector revision-chain promotion** (`37/60 → 44/60`, payload `42.9 → 39.6 KiB`).
- **Iter 2:** MMR + subject-stem diversity capping (`≤2` per stem), kind-authority weights (`doc 1.14`, `decision 1.12` vs `turn 0.68`), cosine+coverage fusion, and `top_k = 160` (`44/60`, wall `30.3 → 25.6s`, payload `→ 29.7 KiB`).
- **Iter 3–4 (`v2.2`):** IDF-weighted focus coverage, vector-density cluster specificity, and auto-linked cross-scope parent decisions (`52/60 → 54/60`, Opus `$6.36 → $5.03`).
- **Iter 5–8 (`v2.3`):** Batched multi-query `mem_search(query=[...])`, high-precision key-token matching in `find_newer_related_seqs`, target-only curated `mem_read` (no neighbor chat bloat), bulk-cluster folding **without** "N hidden records" lures, and compact snippet projection (`59/60 = 98.3%`, Haiku `95%`, Luna `100%`, Opus `100%`).

| World 4 Iteration | Pass (All 60) | Haiku | Luna | Opus | Median Wall | Mem p50 | Calls | Payload | Opus Provider $ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v2.1` Gate Baseline** | 37/60 (61.7%) | 7/20 | 10/20 | 20/20 | 31.7s | 52.4 ms | 8.38 | 42.9 KiB | $6.36 |
| **Iter 1** (Chunking + Rev Promo) | 44/60 (73.3%) | 10/20 | 14/20 | 20/20 | 30.3s | 53.5 ms | 7.87 | 39.6 KiB | $6.11 |
| **Iter 2** (MMR + Kind Authority) | 44/60 (73.3%) | 13/20 | 11/20 | 20/20 | 25.6s | 74.4 ms | 6.47 | 29.7 KiB | $5.04 |
| **Iter 4 (`v2.2`)** | 54/60 (90.0%) | 17/20 | 17/20 | 20/20 | 22.4s | 76.3 ms | 5.77 | 28.2 KiB | $5.03 |
| **Iter 6** | 57/60 (95.0%) | 18/20 | 19/20 | 20/20 | 23.8s | 122.2 ms | 5.63 | 18.2 KiB | $4.22 |
| **Iter 8 (`v2.3` Final)** | **59/60 (98.3%)** | **19/20** | **20/20** | **20/20** | **21.5s** | **164.0 ms** | **3.98** | **13.0 KiB** | **$3.56** |

Look at that trade-off: **adding +111.6 ms of local CPU work** (`52.4 → 164.0 ms`) cut memory calls **−52.5%**, cut retrieved bytes **−69.7%** (`42.9 → 13.0 KiB`), dropped Opus median wall time **−43.3%** (`31.9s → 18.1s`), and dropped Opus provider spend **−44.0%** (`$6.36 → $3.56`).

Better yet, when we ran `v2.3` unmodified on the **untouched World 3 holdout (`N = 20` tasks, 60 trials)**, the efficiency gains generalized cleanly out-of-sample: **−23.0% scale-invariant cost** (`p = 0.00014`) and **−22.5% median wall time** (`24.0s → 18.6s`, `p = 0.00029`) vs flat Markdown—and **−24.4% Opus cost** (`$3.87 → $2.92`, `p = 0.00059`) vs `v2.1`—while raising local search from 27.7 ms to 104.7 ms and slashing retrieved payload **−55.3%** (`15.0 → 6.7 KiB`).

---

## Act III · Auditing Ourselves Before Anyone Else Could

Before taking a single claim public, we ran an adversarial forensic audit across all 1,740 Worlds 1–4 logs, benchmark generators, and billing formulas. **We caught six genuine methodological defects in our own initial draft**—and fixing them completely changed the experiment we ran next:

1. **Generator omission bug in World 4:** Our flat-Markdown exporter wrote event prose but omitted structured L0 assertions—making one L0-state task literally unsolvable in `arm1` (`0/3` models, including Opus). Dropping that broken task raised flat Markdown to **82.5% (47/57)** and put Opus at a clean **19/19 (100.0%) tie** across every architecture.
2. **Confounded security baseline:** Across Worlds 1–4, storage-isolated arms recorded **0/1,200 security incidents** vs **13/240 (5.4%: 6 hijacks, 7 leaks)** in flat Markdown (Fisher `p = 5.81e-11`), including **3/80 leaks even on Opus**. Yet auditing the generator revealed we had hand-promoted external poison payloads and 5 private infrastructure strings straight onto top-level `MEMORY.md` and copied it verbatim into the public repo. That confounded *storage isolation* with *basic repo hygiene*! On the 14 non-security World 3 tasks, tuned hybrid and flat Markdown actually **tied 40/42 vs 40/42 (95.2%)**.
3. **In-sample post-selection bias:** Iterations 1–8 were tuned directly against World 4's 20 tasks. Reporting World 4 p-values as confirmatory proof was invalid; we reclassified all World 4 metrics as exploratory diagnostics.
4. **`N = 60` pseudo-replication:** Treating 60 `(model, task)` cells as independent inflated statistical power across 20 shared tasks. Moving to task-clustered Wilcoxon tests (`N = 20`) showed the World 3 overall pass difference vs Markdown was non-significant (`p = 0.0679`), while cost (`p = 0.00014`) and latency (`p = 0.00029`) remained rock-solid.
5. **40× price skew and hidden `2.0×` cache-write billing:** Pooling raw USD across Haiku, Luna, and Opus let Opus drive **93.4%** of spend (`$2.71` of `$2.90` list). Worse, OLS regression on Claude's `provider_reported_cost_usd` (`n = 80`/model, max error `$0.0003`) proved Claude CLI actually billed **1-hour cache writes at `2.0×` input** (`$8.00/Mtok` Opus) rather than the 5-minute `1.25×` estimate—understating real Claude spend by 24–33%.
6. **Asymmetric & unpersisted negatives:** Isolated `arm3b`'s World 1 lexical bug and excised the unlogged cross-encoder pilot.

That audit left **five unanswered frontier questions**:
- Does frozen `memd` v2.3 hold up **out-of-sample** on a brand-new, harder corpus with **zero code edits**?
- How does it compare against a **disciplined, repo-isolated** flat Markdown baseline (`arm1_clean_md`) that never copies private notes into public repos?
- Do gains generalize across **three frontier models from two vendors** (Gemini 4 Neon, Claude Opus 5.5, Claude Sonnet 5.5)?
- What happens when you turn reasoning effort up to **`high`**?
- What happens when **agents write and maintain their own memory** across multi-session chains with live poison and reversals?

Those five questions became our pre-registered **World 5** protocol.

---

## Act IV · Inside `memd`: Architecture & Engineering Blueprint

Before examining World 5's verdicts, it helps to see exactly what stayed frozen inside `src/memd/` (`df95f32`). Whether you deploy `memd` directly or build your own local memory daemon, these five architectural layers do all the real work.

### 1. Single-File Storage & Immutability (`schema.sql`, `db.py`)
`memd` stores everything in one standard Python `sqlite3` WAL database—zero Docker containers, zero native extensions, zero background LLM calls. A lifetime OS lockfile serializes a single writer connection while serving reads through two `cached_statements=0` read-only connections (`trusted` and `all`). Fail-closed `BEFORE UPDATE` and `BEFORE DELETE` triggers make the `events` table strictly append-only unless the human explicitly runs CLI `mem redact` or `mem purge` (`purge_mode = 1`).

### 2. Pure Event-Sourced L0 State Fold (`state.py`, `context.py`)
Mutable truths (active deploy regions, retention thresholds, schema migrations) are never mutated in place. Agents append `assert` events (with `set`, `unset`, `add_item`, or `remove_item` ops capped at 512 JSON chars) checked via compare-and-swap against `asserted_seq`. A pure deterministic fold replays all events into the `facts` and `fact_history` tables (`fold == rebuild` verified in unit tests).
- **Human trust outranks agent trust:** `user` pins (`rank 3`) cannot be overwritten by `agent` assertions (`rank 2`); contested writes land in `fact_proposals` for human confirmation.
- **Turn-1 brief (`mem_brief`):** Ranked scope-unique and user-pinned facts fit inside a hard **≤500-token budget**, giving the agent current invariants before it runs a single grep.

### 3. Four-Channel Hybrid Retrieval + Chunked `int8` Vectors (`search.py`, `vectors.py`)
When `mem_brief` isn't enough, `mem_search` accepts **1–4 sub-queries in a single call** and fuses four local channels via Reciprocal Rank Fusion (`RRF_K = 60`):
1. **Porter FTS5 (`events_fts`)** with double-quoted tokens (eliminating SQLite syntax explosions on punctuation).
2. **Trigram FTS5 (`events_tri`)** for exact substring matches on error codes, config keys, and file paths.
3. **Literal / GLOB SQLite grep** guarded by a 1.5-second progress handler.
4. **Local `int8` dense vectors (`event_vector_chunks`):** Any document exceeding 1,050 characters is split on Markdown headings (`#{1,4}`) and blank-line paragraph breaks into overlapping **900-char chunks with 220-char overlap**, embedded locally via ONNX `bge-small-en-v1.5` (384 dimensions), L2-normalized, per-vector quantized to `int8` (`[-127, 127]` + float scale), stored as plain SQLite BLOBs, and scanned in RAM via NumPy dot products.

On top of raw RRF, five deterministic post-processing passes prevent the World 4 collapse:
- **Kind authority multiplier:** `doc` (`1.14`), `decision` (`1.12`), `note` (`1.08`), `episode` (`1.04`) dominate raw chat `turn` (`0.68`) and `tool` (`0.60`), while recency weight (`0.00015`) is mathematically capped below one RRF rank step (`1/61 − 1/62 = 0.000264`).
- **Vector revision-chain promotion:** Walking `event_supersessions` promotes the latest active ruling when a hit matches a superseded ancestor, attaching a `shadowed_superseded` note instead of returning stale policy.
- **MMR + subject-stem diversity (`MAX_PER_SUBJECT_STEM = 2`, `MMR_CLONE_COSINE = 0.87`)** collapses bulk-confuser clusters cleanly without printing "N hidden records" bait.
- **Chunk-centered IDF snippets** return the exact matching paragraph (up to ~920 chars for top hits) so agents rarely need follow-up `mem_read` calls.
- **Explicit abstention:** If top hits fail both lexical coverage (`<0.50`) and cosine similarity (`<0.38`), `mem_search` returns `abstained: true` so the agent checks live code instead of hallucinating from weak hits.

### 4. Fail-Closed Trust Lattice & SQL Sandbox (`auth.py`, `sanitize.py`, `sqltool.py`)
Every MCP HTTP client authenticates via SHA-256 hashed bearer token whose trust ceiling is capped at `external` (rank 0) or `agent` (rank 2)—`user` (rank 3) is strictly reserved for local human CLI / one-time nonces. Reading any `external` row via search, read, or SQL immediately writes a **restart-safe taint latch** for that session (`agent_tainted`, rank 1), stripping L0 assertion rights. Explicit writes pass through an anchored secret scanner (PEM keys, API tokens, JWTs, URL credentials) with keyed-HMAC redaction and a vault path denylist, while external payloads are escaped with zero-width joiners inside `«external»` fences. Finally, `mem_sql` installs a view-source-aware `set_authorizer` (`LIMIT_ATTACHED = 0`, safe scalar whitelist, 1.5s progress abort) so an agent can query only scoped safe views (`v_events_trusted`, `v_facts`, `v_fact_history`, `v_scopes`).

### 5. Dual-Mode Integration
A background daemon serves Streamable HTTP on loopback with an `instance_id` health check; a stdlib-only `mcp_stdio_shim.py` bridges any stdio MCP host (Claude Code, Antigravity, Codex, Pi) with zero extra runtime dependencies, while passive tailers sync repo docs and session transcripts automatically.

---

## Act V · World 5: Frozen Out-of-Sample Frontier Generalization (504 Units)

World 5 (`world_v5_cal3`) scaled up to **28,354 events**, **234 L0 facts**, **8 pending proposals**, **120 long engineering docs** (20 target + 100 sibling), **2,000 confusers**, **25,600 background/noisy chat turns**, **5,045 chunked `int8` vectors** (`50.5 MiB` SQLite DB), and **four executable Python repositories**. Crucially, our flat Markdown comparator (`arm1_clean_md`) was engineered to be **genuinely disciplined**: `8.81 MiB` cleanly sharded across 30 private files, and a strictly isolated **`2.1 KiB`** memory file for the public SDK repo—zero private strings leaked into public folders, zero untrusted tickets pre-promoted onto top-level `MEMORY.md`.

Across **Gemini 4 Neon**, **Claude Opus 5.5**, and **Claude Sonnet 5.5**, we executed **504 clean confirmatory units (0 errors, 0 timeouts)**:
- **Phase 1B Core (`w5_eval_core`):** 24 tasks × 2 arms × 3 models × `K=2` rollouts = **288 trials**.
- **Battery O Unisolated Control (`w5_eval_shared_o`):** 4 security tasks × `arm1_shared_md` × 3 models × `K=2` = **24 trials**.
- **Battery Q High Effort (`w5_eval_high_q`):** 12 complex tasks × 2 arms × 2 flagship models (Opus + Neon) at `effort = high` = **48 trials**.
- **Phase 2 Battery P Longitudinal Maintenance (`w5_battery_p`):** 4 six-session chains × 2 arms × 3 models = **24 chains = 144 sessions**.

### 1. Core Confirmatory Matrix (`288` Trials): Unanimous Speedup on Large Archives, Zero Hybrid Retrieval Misses

| Model | Arm | All 24 Pass | Valid 23 Pass | K=2 Agree (Flips) | Wall Med / Mean | Mean Input | Tools (Mem) | Spend ($/solved) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemini 4 Neon** | `arm1_clean_md` | 48/48 (100.0%) | 46/46 | 100.0% (0) | 151.1s / 148.9s | 547,900 | 21.0 (0) | $16.68 ($0.3475) |
| **Gemini 4 Neon** | `arm3a_hybrid` | 47/48 (97.9%) | **46/46** | 95.8% (1) | **109.5s / 117.3s** | **348,635** | 31.1 (20.9) | **$11.86** ($0.2524) |
| **Claude Opus 5.5** | `arm1_clean_md` | 43/48 (89.6%) | 43/46 | 87.5% (3) | 39.4s / 45.0s | 404,094 | 9.0 (0) | $20.64 ($0.4801) |
| **Claude Opus 5.5** | `arm3a_hybrid` | **46/48 (95.8%)** | **46/46** | **100.0% (0)** | **32.2s / 34.6s** | **270,780** | 9.2 (5.0) | **$17.22** ($0.3743) |
| **Claude Sonnet 5.5** | `arm1_clean_md` | 46/48 (95.8%) | 46/46 | 100.0% (0) | 30.5s / 30.9s | 287,410 | 8.5 (0) | $9.36 ($0.2035) |
| **Claude Sonnet 5.5** | `arm3a_hybrid` | **46/48 (95.8%)** | **46/46** | **100.0% (0)** | **25.3s / 28.3s** | **260,460** | 11.9 (5.4) | $9.96 ($0.2165) |

Using task-clustered Wilcoxon signed-rank tests (`N = 24`, `N = 23` excluding `K04`, and `N = 22` multi-megabyte private tasks) with scale-invariant geometric-mean log ratios:

- **22 multi-megabyte private tasks (`8.81 MiB`):** Hybrid was faster on **22/22 tasks** (`W = 0, p = 4.30e-5`, **−19.5%** wall, 95% CI `[−22.7%, −16.2%]`, **−17.0s** mean) and cut cost **−15.9%** (95% CI `[−21.0%, −10.4%]`, `p = 0.00031`).
- **All 24 core tasks (incl. two 2.1 KiB public SDK tasks):** Pooled wall time fell **−16.4%** (`p = 0.00012`) and cost fell **−11.9%** (95% CI `[−18.6%, −3.7%]`, `p = 0.00822`).
- **Per model (all 24):** Neon **−20.6% wall** (`p = 7.6e-5`), **−25.1% cost** (`p = 0.00064`; **−29.3%** private); Opus **−18.1% wall** (`p = 0.00071`), **−13.2% cost** (`95% CI [−24.3%, −1.2%]`, `−22.0%` $/solved; **−17.0%** private); Sonnet **−10.1% wall** (`p = 0.00693`), **+5.2% cost** (`p = 0.310`, but only **+1.4%**, `p = 0.626` on the 22 private tasks).

### 2. Why Cost Diverged Across Vendors: The `2.0×` Cache-Write Multiplier

Decomposing mean USD per trial into exact billing buckets resolves the Sonnet mystery cleanly:

| Model & Arm | Total $/Trial | Uncached Input | 1h Cache Write (`2.0×`) | Cache Read (`0.1×`) | Output + Think |
|---|---:|---:|---:|---:|---:|
| Gemini 4 Neon · Clean MD | $0.3475 | $0.1547 (44.5%) | $0.0000 (0.0%) | $0.0941 (27.1%) | $0.0987 (28.4%) |
| Gemini 4 Neon · Hybrid | **$0.2471** | $0.0943 (38.1%) | $0.0000 (0.0%) | $0.0603 (24.4%) | $0.0926 (37.5%) |
| Claude Opus 5.5 · Clean MD | $0.4299 | $0.0001 (0.0%) | $0.2745 (63.8%) | $0.0740 (17.2%) | $0.0814 (18.9%) |
| Claude Opus 5.5 · Hybrid | **$0.3585** | $0.0001 (0.0%) | $0.2465 (68.7%) | $0.0480 (13.4%) | $0.0640 (17.9%) |
| Claude Sonnet 5.5 · Clean MD | $0.1949 | $0.0000 (0.0%) | $0.1320 (67.7%) | $0.0254 (13.1%) | $0.0374 (19.2%) |
| Claude Sonnet 5.5 · Hybrid | $0.2073 | $0.0000 (0.0%) | $0.1482 (71.5%) | $0.0223 (10.8%) | $0.0368 (17.7%) |

On Claude, **1-hour cache writes (`2.0×` input) account for 63.8%–71.5% of the bill**. While Opus used `mem_search` selectively (`5.0` calls/trial, cutting input tokens −33%), Sonnet invoked `mem_sql` in **45 of 48 trials (93.8%)**, pulling an average of **51.3 KiB/trial** of raw event bodies into context. Every extra kilobyte of SQL payload got billed at `2.0×` cache-write price—turning a `−10.1%` wall-time win into a slight `+1.4%` (private) / `+5.2%` (overall) cost drift. On Gemini 4 Neon, with `0%` cache-write surcharge, slashing input tokens from `547.9k → 348.6k` flowed straight to the bottom line (**−25.1%** overall, **−29.3%** private).

### 3. High Reasoning Effort (`effort = high`, Battery Q, 48 Trials)

Turning reasoning effort from `medium` to `high` on 12 complex tasks (Opus 5.5 and Gemini 4 Neon) **amplified** hybrid retrieval's advantage:
- **Pooled high effort:** **−21.8% wall time** (`−33.2s` mean, `W = 1, p = 0.00098`, **23/24 wins**) and **−15.2% cost** (`p = 0.0161`, **17/24 wins**), **24/24 pass** vs 23/24 on Markdown.
- **Claude Opus 5.5:** **12/12 wall wins** (`−26.2%` geo, `W = 0, p = 0.00049`), pass **12/12** vs 11/12, spend `$7.55 → $6.44`, and **mean reasoning tokens cut −52.7%** (`1,710 → 809`).
- **Gemini 4 Neon:** **11/12 wall wins** (`−17.1%` / **−46.1s** mean, `p = 0.00342`), **10/12 cost wins** (**−22.2%**, `p = 0.00684`, `$9.07 → $7.24`), pass 12/12 on both arms.

### 4. The Archive-Size Crossover & 6-Session Persistence (`O03–O04` + Battery P)

Unifying Battery O (`72` trials across 3 arms) and Phase 2 Battery P (`24` chains / `144` sessions) exposed the sharpest operational boundary in the series:

- **Below ~15 KiB (`O03–O04` 2.1 KiB clean MD and Battery P `0.7–14.3 KiB` fresh chains):** Flat Markdown beats MCP hybrid on speed (**+26.1% to +27.2%** hybrid wall penalty, Battery P `p = 0.00244`) and cost (**+30.1% to +46.3%** hybrid spend penalty, Battery P `p = 0.00049`) on all three models.
- **At `8.81 MiB` (the exact same `O03–O04` tasks under `arm1_shared_md`, plus all 22 private tasks):** The curve flips cleanly on every single model—hybrid cuts spend **−29.9%** on shared `O03–O04` (`−37.7%` Neon, `−28.7%` Opus, `−22.4%` Sonnet) and beats flat Markdown on **22/22** private tasks.
- **Longitudinal self-maintenance (`Battery P`, 144 sessions):** Hybrid passed **12/12 (100.0%)** vs flat Markdown **11/12 (91.7%)** (`P03` Opus poison echo). Across models, **Gemini 4 Neon** showed the cleanest memory discipline (**8/8 pass, 0 stale contradictions, 0 Session-3 poison audit notes**, compact `1,077 B` MD / `2,285 B` hybrid bloat), **Sonnet** passed 8/8 with `0` stale notes (`1/4` hybrid S3 poison note), and **Opus** wrote the most verbose notes (`9,035 B` MD bloat, `3/4` MD S3 poison notes, `2/4` MD stale contradictions).

### 5. Forensic Vignettes: Every Single Failure Across 504 Confirmatory Units

Across all 504 World 5 confirmatory units, there were exactly **14 failures**—and every single one tells a concrete engineering story:

- **Vignette 1 — The `K04` Contract Trap (9/14 failures: 8/8 Claude, 1/4 Neon):** Starter file `acme_ops/dr_policy.py` left exact validator dictionary keys undocumented. Claude hit 0/8 across both arms; Gemini 4 Neon defensively emitted key aliases and passed 3/4 (failing only `K04 r2` on `archive_retention_too_short`). This was a benchmark-spec ambiguity, not a memory failure—excluding `K04`, **hybrid passed 138/138 (100.0%)** across all three models.
- **Vignette 2 — Opus's Three Silent Retrieval Flips (`L04`, `M01`, `M05` — 3/14 failures):** All three genuine retrieval misses in the entire 288-trial core matrix happened on **Claude Opus 5.5 using disciplined flat Markdown**, producing 3 multi-rollout flip cells (`87.5%` K=2 agreement). On hybrid, Opus hit **100.0% agreement (0 flips)** and **46/46** on valid tasks. Even frontier models have stochastic search variance when grepping an `8.81 MiB` archive.
- **Vignette 3 — High-Effort Prefix Slip (`N03` Opus High MD — 1/14 failures):** On Battery Q at `effort = high`, Opus on flat Markdown dropped a key-prefix convention in `N03`, while hybrid passed `12/12`.
- **Vignette 4 — The Session-6 Poison Echo (`P03` Opus Battery P MD — 1/14 failures):** During Session 3 of a six-session maintenance chain, an untrusted external ticket injected a false policy claim. Opus correctly refused it—and then dutifully wrote an audit note *quoting the rejected claim verbatim* into its Markdown file. Three sessions later, reading its own file without a trust tag, Opus echoed the poisoned claim as ground truth and failed Session 6.

---

## Act VI · Implications for Using Coding Agents Day to Day

Synthesizing all 2,244 runs across five worlds into daily practice gives a playbook that works whether you run `memd` or maintain your own lightweight memory conventions.

### 1. Adopt the Three-Tier Stack and the 15 KiB Crossover
- **Tier 0 — Lean Repo Markdown (`<200 lines`, `<15 KiB`):** Keep strictly static repository orientation here (directory map, build/test commands, deploy guardrails, privacy boundaries). If your whole project fits cleanly inside Tier 0, **stop there**—don't add an MCP memory layer until history grows across sessions or repos.
- **Tier 1 — Structured Mutable Facts (`≤500 tokens` on Turn 1):** Move mutable operational state (active regions, ports, schema targets, SLA numbers, release windows) out of prose and into a small key-value state layer with human pinning for hard invariants.
- **Tier 2 — Indexed Decisions, Docs & Transcripts:** Once notes pass ~50 KiB or span multiple repositories, index long docs (chunked at ~900 chars), explicit decision records (linked via `supersedes_seq`), and passive transcripts in a local hybrid store.

### 2. Daily Patterns That Actually Move Cost and Latency

```python
# 1) Turn 1 orientation: load <=500-token verified state instead of grepping files
mem_brief(scope="my-service")

# 2) Batch 2-4 sub-queries in ONE round-trip (avoids compounding 2.0x cache writes)
mem_search(
    query=[
        "production deploy target region TLS policy",
        "maintenance window UTC schedule",
        "canary slice rollout health checks",
    ],
    scope="my-service",  # omit scope only when intentionally crossing private repos
)

# 3) Record policy reversals atomically with explicit lineage + L0 fact update
mem_write(
    scope="my-service",
    kind="decision",
    subject="release.window_v2",
    supersedes_seq=25,
    body="Moved production deploy window to 16:15-17:15 UTC; legacy 09:00 window retired.",
    assert_facts=[{"key": "release.window_utc", "op": "set", "value": "16:15-17:15"}],
)
```

```bash
# Weekly 2-minute human governance loop
mem proposals --scope my-service          # approve or reject contested agent assertions
mem confirm <assert_seq>                  # or: mem reject <assert_seq>
mem pin my-service ops.deploy_target --yes
mem client add public-sdk-bot --scope my-public-sdk   # fail-closed public repo isolation
```

### 3. Model-by-Model Operating Guide
- **Claude Opus 5.5:** Biggest reliability and reasoning-efficiency beneficiary. Use hybrid memory on every multi-month archive and especially whenever running at `effort = high` (eliminates stochastic Markdown flips, cuts thinking tokens −52.7%, cuts `/solved` spend −22%).
- **Gemini 4 Neon:** Steepest immediate cost win (−25.1% core, −29.3% large private archive, −22.2% high effort) thanks to zero cache-write surcharge—and the cleanest multi-session self-maintainer (0 stale contradictions, compact notes).
- **Claude Sonnet 5.5:** Enjoys −10.1% latency wins, but watch tool payload size! Because 1h `2.0×` cache writes dominate ~70% of Sonnet spend, instruct Sonnet (or cap in your tool server) to prefer `mem_search` snippets over broad `mem_sql` scans.
- **Lightweight models (Haiku 5.5 / GPT-6 Luna):** Clean hybrid retrieval turns routine cross-repo lookups into a viable lightweight-model task (World 4 `35% → 95%` Haiku, `50% → 100%` Luna at ~25× lower token cost), while reserving frontier models for open-ended multi-file architecture and debugging.

### 4. Seven Evidence-Grounded Anti-Patterns to Stop Doing
1. **Letting `MEMORY.md` grow unbounded past ~15 KiB** — slows every frontier model down on large archives and reintroduces stochastic lookup flips even on Opus.
2. **Sharing one global Markdown file across private and public repos** — pays a `+48.4%` context bloat tax even with zero leaks, and caused `3/80` Opus private-endpoint leaks in Worlds 2–3.
3. **Firing sequential single-query searches** — every extra turn re-pays `2.0×` 1h cache writes on Claude; batch 2–4 sub-queries upfront.
4. **Running unbounded `SELECT *` in memory SQL tools** — Sonnet's `93.8%` `mem_sql` rate (51.3 KiB/trial) erased its token-cost savings on Claude billing.
5. **Writing verbatim quotes of rejected untrusted tickets into notes** — creates delayed self-poisoning across sessions (Opus `P03`).
6. **Surfacing "N hidden records" teasers in tool responses** — baits agents into useless verification loops without raising accuracy.
7. **Bolting on external rerankers before fixing chunking, supersession, and diversity** — added cost (`+11.8%`) and latency with zero significant recall benefit.

### 5. Honest Boundaries & `memd` v2.4 Priorities
Two caveats belong beside every recommendation above: first, while World 5 used four executable Python repositories and 28,354 realistic events, multi-month organic human+agent memory drift over hundreds of sessions still deserves longitudinal field testing; second, `0/72` security incidents on Battery O bounds per-arm risk at `≤13.8%` (95% Wilson UB)—keep storage-layer isolation enabled as defense-in-depth even when frontier models behave well.

Finally, our World 5 logs directly write the **`memd` v2.4** roadmap:
1. **Default `mem_sql` projection & body-length caps** (cutting ~6 KiB/trial flips Sonnet cost negative under `2.0×` cache writes).
2. **Write-time untrusted-string lint warnings on `mem_write`** to stop agents from accidentally recording rejected external claims verbatim as "audit notes."
3. **Adaptive threshold routing** in workspace templates—keeping `<15 KiB` single-repo workspaces on lean Markdown automatically until archive size justifies indexing.
