# What 2,244 Live Agent Runs Taught Us About Memory in Day-to-Day Coding

*Five escalating synthetic worlds, an adversarial self-audit, a frozen out-of-sample frontier study across Gemini 4 Neon, Claude Opus 5.5, and Claude Sonnet 5.5—and the pragmatic rules that actually survive contact with real engineering work.*

---

Every developer who uses coding agents daily ends up inventing the same hack on week one: a `MEMORY.md` or `CLAUDE.md` file at the root of the workspace. On day one, it feels like magic. You drop in your build commands, deploy targets, and a couple of gotchas, and the agent stops making rookie mistakes.

Six months later, that file—or the folder of markdown notes it spawned—has quietly turned into a multi-megabyte junk drawer. Old architectural decisions sit next to the ones that overturned them. Chat logs and ticket excerpts creep in. Your agent slows down, burns cache tokens rereading dead ends, and occasionally ships a stale policy from three sprints ago.

The natural engineering reflex is to replace flat files with a "proper" memory system: a local database, embeddings, maybe a neural reranker. **We ran a five-world empirical series—1,740 pilot and ablation trials across Worlds 1–4 plus 504 frozen confirmatory sessions in World 5, totaling 2,244 live agent runs with zero crashes—to test whether that instinct is actually right.**

The honest answer turned out to be much sharper, and much more useful day to day, than either "just use Markdown" or "put everything in a vector database."

> **The core finding:** Memory architecture has a sharp **~15 KiB archive-size crossover**—and its biggest day-to-day payoff on frontier models is not magic recall, it is **latency, billing physics, variance suppression, and fail-closed containment** once your project history grows past a few kilobytes.

### Headline Numbers From the Frozen Frontier Study (World 5)

- **22 / 22 tasks faster on an 8.81 MiB private archive:** Frozen `memd` v2.3 beat disciplined, repo-isolated flat Markdown on **every single multi-megabyte task** (`W = 0`, `p = 4.30e-5`, **−19.5%** geometric-mean wall time, **−17.0s** mean) and cut scale-invariant cost **−15.9%** (95% CI `[−21.0%, −10.4%]`, `p = 0.00031`).
- **Zero retrieval misses on hybrid (`138 / 138 = 100.0%` valid core tasks):** Excluding one task with undocumented starter-file dictionary keys (`K04`), hybrid passed **138/138** versus disciplined Markdown **135/138 (97.8%)**—and eliminated all 3 multi-rollout retrieval flips on Opus (`L04`, `M01`, `M05`) plus a Session-6 poison echo (`P03`).
- **Sharp reversal below ~15 KiB:** On tiny isolated stores (`2.1 KiB` public SDK Markdown and `0.7–14.3 KiB` fresh 6-session chains), flat Markdown was **26–27% faster** and **30–46% cheaper** across all three frontier models.
- **High reasoning effort amplified savings:** At `effort = high` (Battery Q, 48 trials on Opus + Neon), hybrid won **23/24** on latency (**−21.8%**, `p = 0.00098`) and **17/24** on cost (**−15.2%**, `p = 0.0161`), cutting Opus reasoning tokens by **−52.7%**.

---

## 1. Five Worlds in Five Minutes: How We Got Here (and Caught Our Own Mistakes)

To avoid building a toy benchmark that flattered our own tool, we escalated corpus size, distractors, and realism across five distinct worlds:

| Phase | Scale & Workload | Models Tested | What Broke or Reversed |
|---|---|---|---|
| **Worlds 1–3** (900 trials) | 3k → 15.5k events; 0.95 → 3.02 MiB MD; 450 confusers | Haiku 5.5, GPT-6 Luna, Opus 5.5 | No-memory collapsed (10% → 5%). Lexical-only missed paraphrases. Shared MD suffered 12/180 hijacks & leaks (even 3 leaks on Opus). |
| **World 4 Gate + Hillclimb** (720 trials) | 13.8k events; 44 long 6 KB docs; 1,200 sibling confusers; 115 facts | Haiku 5.5, GPT-6 Luna, Opus 5.5 | **Plot twist:** baseline `memd` v2.1 *lost* to flat MD (61.7% vs 82.5% valid). 8 iterations of retrieval engineering raised v2.3 to 59/60 (98.3%) and cut Opus spend −44% ($6.36 → $3.56). |
| **Adversarial Self-Audit** | Full log, code & billing audit of all 1,740 W1–W4 trials | — | Caught 6 defects in our own study: 1 broken MD export task, a pre-seeded security confound, in-sample tuning bias, `N=60` pseudo-replication, 40× USD skew, and 1-hour `2.0×` Claude cache-write billing. |
| **World 5 Confirmatory** (504 units) | **Frozen v2.3**; 28,354 events; 120 long docs; 2,000 confusers; **8.81 MiB** private + **2.1 KiB** clean public MD; 4 Python repos | **Gemini 4 Neon, Claude Opus 5.5, Claude Sonnet 5.5** | Verified out-of-sample against *disciplined* repo-isolated MD, high-effort reasoning (Battery Q), 3-arm security (Battery O), and 6-session agent-authored memory chains (Battery P). |

Two moments in that arc matter most for practitioners.

**First, naive hybrid retrieval loses to Markdown on hard corpora.** When we introduced 6 KB engineering docs and 1,200 near-duplicate sibling confusers in World 4, `memd` v2.1's whole-document embeddings blurred long sections past the 512-token encoder window, terse policy reversals didn't match old terminology, and naive reads dumped 42.9 KiB of clutter into context per trial. It scored 61.7% against flat Markdown's 82.5%. Fixing retrieval hygiene over 8 iterations traded **+112 ms of local CPU** (`52.4 → 164.0 ms`) to cut memory tool calls **−52.5%** (`8.38 → 3.98`) and retrieved bytes **−69.7%** (`42.9 → 13.0 KiB`). On the untouched World 3 holdout, those exact changes cut scale-invariant cost **−23.0%** (`p = 0.00014`) and median wall time **−22.5%** (`p = 0.00029`).

**Second, auditing ourselves exposed the real question.** In Worlds 1–4, Claude Opus 5.5 already sat at 100% accuracy on valid tasks, and the flat Markdown baseline had unhygienically copied private strings into a public repo. So we froze `src/memd/` completely (zero code edits verified by empty `git diff`), built an unseen `50.5 MiB` SQLite / `8.81 MiB` Markdown World 5 across four executable repositories, gave flat Markdown *strict repo-isolated hygiene* (`arm1_clean_md`), and ran **504 confirmatory units** across three frontier models from two vendors.

That test revealed the sharpest empirical boundary in the entire series: **archive size.**

| Cohort / Natural Experiment | Archive Size | Hybrid Wall Δ (Geo) | Hybrid Cost Δ (Geo) | Winner |
|---|---:|---:|---:|---|
| Public SDK tasks `O03–O04` (isolated) | 2.1 KiB MD | **+27.2%** | **+46.3%** | Flat Markdown |
| Phase 2 Battery P (24 chains / 144 sessions) | 0.7–14.3 KiB | **+26.1%** (`p=0.0024`) | **+30.1%** (`p=0.00049`) | Flat Markdown (cost/speed); Hybrid 12/12 vs 11/12 pass |
| Same `O03–O04` tasks (unisolated shared MD) | 8.81 MiB MD | **−13.4%** | **−29.9%** | Hybrid (−22.4% to −37.7% cost across all 3 models) |
| All 22 Private Archive tasks (`w5_eval_core`) | 8.81 MiB MD | **−19.5%** (`W=0, p=4.3e-5`) | **−15.9%** (`p=0.00031`) | Hybrid (**22/22 tasks faster**) |

Look at `O03–O04`: **identical tasks, identical models, identical prompts.** When the public repo's Markdown was a clean 2.1 KiB file, calling an MCP memory server added +27% latency and +46% cost. The instant those exact tasks sat inside an 8.81 MiB shared Markdown store, the sign flipped cleanly on every model: hybrid cut spend −22% to −38%.

---

## 2. Inside `memd`: The Architecture That Made Local Memory Actually Work

You don't need to adopt `memd` to benefit from these findings—but you *do* need to understand the architectural principles behind it, because our World 4 collapse proved that bolting generic embeddings onto a folder of text makes agents slower and worse.

`memd` is a **zero-LLM, single-file local daemon** (SQLite WAL + Python + ONNX `bge-small-en-v1.5`, exposed via Streamable HTTP and a stdlib stdio MCP shim). Every subsystem exists because a simpler approach failed in our trials:

1. **Immutable Append-Only Event Log + Folded L0 Verified State:** All memory writes land in an append-only `events` table guarded by SQLite `BEFORE UPDATE`/`BEFORE DELETE` triggers (`redacted_at` soft-redaction and explicit CLI purge only). Mutable ground truth—deploy targets, active ports, retention windows—is folded deterministically from `assert`, `pin`, and `resolve` events into an **L0 state table** (`fold == rebuild` invariant). Conflicting agent assertions fail compare-and-swap (`asserted_seq`) and route to a human `fact_proposals` queue instead of silently overwriting truth. On Turn 1, `mem_brief(scope)` delivers pinned and scope-unique facts in **≤500 tokens**, eliminating blind directory grep.
2. **Multi-Channel Hybrid Read Path With Section-Chunked `int8` Vectors:** `mem_search` accepts **1–4 batched sub-queries in one round-trip** and fuses four local channels via Reciprocal Rank Fusion (`k = 60`): double-quoted Porter FTS5, Trigram FTS5 (for exact symbols, paths, and error codes), timeout-bounded SQLite literal/GLOB grep, and an in-RAM NumPy cosine scan over **plain-BLOB `int8`-quantized 384-d `bge-small-en-v1.5` vectors** (no native SQLite vector extensions required). Any document over 1,050 characters is split along Markdown headings and paragraphs into overlapping **900-char chunks (220-char overlap)** so policy rules buried deep inside a 6 KB RFC remain directly retrievable and snippet-centered.
3. **Lineage & Noise Hygiene (The Real Secret Sauce):** Raw hybrid search still drowned in 2,000 sibling confusers and stale drafts until we added four ranking invariants:
   - **Kind authority:** curated `doc` (1.14×) and `decision` (1.12×) outrank raw chat `turn` (0.68×) and `tool` (0.60×) noise, while recency is strictly capped smaller than a single RRF rank step so recent chatter never buries canonical rules.
   - **Vector revision-chain promotion:** explicit `supersedes_seq` links automatically promote the newest ruling even when the query uses legacy terminology from the superseded event.
   - **MMR + bulk-cluster folding:** capping results at ≤2 per subject stem and folding dense vector clusters stops 1,200 near-duplicate regional logs from consuming the top-k budget—and we deliberately *removed* "N hidden records" teasers after traces showed agents wasting verification turns chasing them.
   - **Token-coverage + cosine abstention:** when neither lexical coverage (≥0.50) nor vector similarity (≥0.38) clears threshold, `mem_search` explicitly abstains rather than returning plausible junk.
4. **Fail-Closed Defense-in-Depth:** Every MCP bearer token is capped at `external` or `agent` trust (never `user`). Reading any untrusted external record flips a restart-safe **session taint latch** that strips write/assert privileges. Writes pass through a keyed-HMAC secret redactor and vault denylist; external text is escaped inside `«external»` fences; and `mem_sql` runs through a view-source-aware SQLite `set_authorizer` (`LIMIT_ATTACHED = 0`, 1.5 s progress abort) exposing only scoped safe views (`v_events_trusted`, `v_facts`, `v_scopes`).

**What didn't work:** Adding external client-side rerankers (`arm3b`) delivered no statistically significant accuracy gain over tuned local hybrid retrieval on vector-backed Worlds 2–3 (`p = 0.1797`) while increasing cost (`+11.8%`, `p = 0.0187`) and latency (`p = 0.00012`). Fix chunking, supersession, and payload trimming before reaching for another neural model.

---

## 3. Three Surprises That Change Daily Economics and Reliability

### Surprise 1: Provider Billing Physics Splits Cost Outcomes Across Vendors

Across the 24 World 5 core tasks (`288` trials), **all three frontier models got significantly faster** with hybrid memory—yet their dollar deltas diverged sharply:

| Model (All 24 Core Tasks) | Valid 23 Pass (MD → Hyb) | K=2 Flips (MD → Hyb) | Wall Δ (95% CI, p) | Cost Δ (95% CI, p) | Primary Spend Driver |
|---|---:|---:|---:|---:|---|
| **Gemini 4 Neon** | 46/46 → **46/46** | 0 → 1 (`K04`) | **−20.6%** (`p=7.6e-5`) | **−25.1%** (`p=0.00064`) | 0% cache-write surcharge; input fell 548k → 349k |
| **Claude Opus 5.5** | 43/46 → **46/46** | 3 → **0** | **−18.1%** (`p=0.00071`) | **−13.2%** (`−22.0%` $/solv) | 63.8–68.7% 1h `2.0×` cache writes; −33% total input |
| **Claude Sonnet 5.5** | 46/46 → **46/46** | 0 → 0 | **−10.1%** (`p=0.0069`) | **+5.2%** (`p=0.31`; **+1.4%** private) | 67.7–71.5% 1h `2.0×` cache writes + **93.8% `mem_sql` rate** (51.3 KiB/trial) |

Ordinary least-squares reconciliation on Claude CLI telemetry revealed a billing mechanic almost no prompt engineer accounts for: **1-hour prompt-cache writes bill at `2.0×` base input price** (not the 5-minute `1.25×` rate) and represent **64% to 72% of total Claude spend**. Meanwhile, Gemini bills **0% cache-write surcharge**.

That explains everything. When Gemini 4 Neon swaps raw Markdown reads for compact MCP snippets, every token saved cuts uncached input immediately (**−25.1%** overall, **−29.3%** on the 22 large private tasks, `$16.68 → $11.86`). On Claude Sonnet 5.5, however, the agent aggressively called `mem_sql` in **45/48 trials (93.8%)**, pulling 51.3 KiB/trial of unprojected rows—every extra kilobyte of tool output got rewritten into the 1-hour cache at `2.0×`, erasing the savings from skipping Markdown (`+1.4%`, `p = 0.626` on the 22 large private tasks).

**Day-to-day implication:** On `2.0×` cache-write models, **payload bytes per tool call are your real currency.** Batching queries and capping SQL/read output matters twice as much on Claude as on Gemini.

### Surprise 2: Thinking Harder (`effort = high`) Makes Clean Retrieval Pay Off *More*

A reasonable guess is that giving a frontier model a bigger reasoning budget lets it brute-force flat Markdown. Battery Q (`N = 12` tasks, `48` high-effort trials on Opus 5.5 and Gemini 4 Neon) proved the exact opposite:

- **Pooled high-effort savings widened** to **−21.8% wall time** (`−33.2s` mean, `W = 1`, `p = 0.00098`, **23/24 wins**) and **−15.2% cost** (`p = 0.0161`, **17/24 wins**).
- **Claude Opus 5.5** won **12/12 tasks on latency** (`−26.2%`, `W = 0`, `p = 0.00049`), passed **12/12** vs 11/12 on Markdown, and cut mean reasoning tokens by **−52.7%** (`1,710 → 809`).
- **Gemini 4 Neon** won **11/12 on latency** (**−46.1s** mean, `p = 0.00342`) and **10/12 on cost** (**−22.2%**, `p = 0.00684`, `$9.07 → $7.24`).

When a high-effort agent searches noisy Markdown, it doesn't just pay for extra file reads—it burns expensive thinking tokens cross-checking conflicting passages and hedging uncertainty.

### Surprise 3: Frontier Hygiene Stops Naive Hijacks—Until Multi-Session Drift Sets In

When we stripped away Worlds 1–3's confounded pre-seeded exposure and gave flat Markdown strict repo isolation in World 5 Battery O (`72` trials across 3 arms × 3 models), **every arm recorded 0/24 hijacks and 0/24 private-string leaks** (Fisher `p = 1.0`, Wilson 95% upper bound `13.8%`/arm). Modern frontier models with clean workspace boundaries don't fall for obvious prompt injections.

Yet two real-world failure modes remained:
1. **The unisolated bloat tax:** Dropping shared private notes into a single Markdown store (`arm1_shared_md`) immediately added **+48.4% spend** (`$3.74 → $5.55`), even with zero leaks.
2. **Longitudinal memory drift (`Battery P`, 24 six-session chains / 144 sessions):** When agents maintained their *own* memory across six sequential sessions (with an untrusted external poison ticket introduced in Session 3), **Opus on flat Markdown logged the rejected poison verbatim in Session 3 and then echoed it as fact in Session 6 (`P03`)**, failing the final session. Hybrid passed **12/12 (100%)** vs flat Markdown **11/12 (91.7%)**—and Gemini 4 Neon stood out across both arms with **8/8 PASS, 0 stale contradictions, and 0 Session-3 poison notes**.

---

## 4. The Day-to-Day Playbook for Coding With Agents

Translate all 2,244 runs into daily engineering practice, and six concrete rules cover almost every decision you face.

### Rule 1: Follow the 15 KiB Crossover—Don't Over-Engineer Small Repos
If a project is fresh, single-repo, and its durable rules fit under **~200 lines (~10–15 KiB)**, stay on a clean, repo-scoped `AGENTS.md` / `CONTEXT.md`. Adding an MCP memory round-trip on a 2 KiB file slows every model down by 26–27% and raises cost 30–46%. Flip on an indexed hybrid memory store once history spans multiple months, multiple repos, or dozens of evolving specs.

### Rule 2: Run a Strict 3-Tier Memory Stack
Keep each kind of knowledge where it behaves best:
- **Tier 0 — Static Repo Markdown (`<200 lines`, always in context):** Repo map, build/test commands, hard safety rules, privacy boundaries. *Never* append session journals, changelogs, or untrusted tickets here.
- **Tier 1 — Structured Mutable Facts (`≤500 tokens`, Turn-1 brief):** Active deploy targets, schema versions, policy thresholds, current schedules. Store as atomic key-value state with human pinning for invariants.
- **Tier 2 — Indexed Decisions, Docs & Transcripts (queried on demand):** ADRs, RFCs, postmortems, and passive chat transcripts. Search via batched hybrid queries; record reversals with explicit `supersedes` links instead of relying on agents to notice a newer chat turn.

### Rule 3: Match Your Workflow to Model & Billing Physics
- **High-effort reasoning (Opus / Neon at `high`):** Always feed clean, pre-indexed retrieval—this is where hybrid saves the most time (`−22%` to `−26%`) and cuts Opus thinking tokens in half.
- **Claude models (`2.0×` 1-hour cache writes):** Batch 2–4 sub-queries into a single `mem_search` call, rely on centered snippets instead of full-doc `mem_read`, and cap `SELECT` projections in `mem_sql` (never `SELECT *` on long bodies).
- **Gemini 4 Neon (`0%` cache-write surcharge):** Hybrid pays off immediately and steeply (`−25%` to `−29%` cost); Neon also proved the cleanest self-maintainer in multi-session chains (`0` stale contradictions, compact notes).
- **Lightweight models (Haiku / Luna):** Clean hybrid retrieval is a force multiplier—in World 4 it closed the gap with frontier models on structured lookup tasks (`35% → 95%` Haiku, `50% → 100%` Luna, at ~25× lower model pricing), though complex multi-file synthesis still belongs to frontier tiers.

### Rule 4: Enforce Storage-Layer Isolation for Public Repos
Never share one global memory file across private infrastructure and public repositories. Even frontier models occasionally leaked private endpoints when shared Markdown exposed them (`3/80` on Opus in Worlds 2–3), and shared files tax every public-repo session by `+48%` in wasted context.

### Rule 5: Never Write Rejected Untrusted Claims Verbatim Into Memory
Opus's only failure across 24 longitudinal chains (`P03`) came from being *too* thorough: it wrote an audit note quoting a rejected external poison claim in Session 3, then trusted its own note three sessions later. When an agent rejects an untrusted external instruction, discard it—or store only a terse metadata flag, never the poisoned payload itself.

### Rule 6: Spend 100 ms Locally to Save 20 Seconds in the Cloud
If you build your own agent memory layer, skip external rerankers and put your engineering effort into four high-leverage primitives: **overlapping section chunking (~900 chars), explicit supersession links, kind-authority + cluster diversity capping, and compact snippet projection.**

---

## 5. Honest Limits & What Comes Next

Three boundaries keep these conclusions calibrated:
1. **Synthetic corpora vs. messy human orgs:** World 5 used four real executable Python repos and 28,354 realistic events, but multi-month organic human+agent memory drift over hundreds of sessions remains to be measured in the wild.
2. **Zero-incident security bounds:** `0/72` Battery O incidents puts the 95% Wilson upper bound at `13.8%` per arm—reassuring, not a mathematical proof of immunity. Keep storage-layer ACLs as defense-in-depth.
3. **Clear `memd` v2.4 engineering targets:** Our World 5 traces directly pinpoint two cheap wins for the next release: (a) default column/body projection caps on `mem_sql` (trimming ~6 KiB/trial flips Sonnet cost negative under `2.0×` cache writes), and (b) write-time lint warnings on `mem_write` when an agent tries to store verbatim strings from an untrusted source.
