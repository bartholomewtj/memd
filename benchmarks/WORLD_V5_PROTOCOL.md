# World 5 Pre-Registered Frontier Generalization Study Protocol

**Status:** Pre-registered specification (locked before running any World 5 evaluation trials)  
**Target Repository:** the memd repo root (retrieval engine **frozen at v2.3** — zero retrieval tuning permitted on World 5!)  
**Primary Goal:** Determine whether local hybrid memory (`SQLite + FTS5 + chunked int8 vectors + L0 verified state + deterministic trust/scope isolation`) generalizes beyond lightweight models to **frontier / smart models** (`Claude Opus 5.5`, `Claude Sonnet 5.5`, `GPT-6.2 Astra` / `GPT-6 Astra`, and `Gemini 4 Neon`), across **accuracy, real billing economics, wall-clock latency, security containment, and longitudinal agent-authored memory maintenance**.

---

## 1. Mandatory Methodological Corrections (From Adversarial Audit of Worlds 1–4)

Every defect uncovered in the Worlds 1–4 audit MUST be prevented by construction in World 5:

1. **Automated Ground-Truth Solvability Gate (Fixes the `I04` Omission Bug):**
   - `tests/test_world_v5_solvability.py` MUST verify programmatically before any live trial runs that 100% of required ground-truth facts, numbers, identifiers, and structured assertions exist in EVERY evaluated memory arm (`arm1_clean_md`, `arm1_shared_md`, `arm3a_hybrid`).
2. **Eliminate the Strawman Comparator — Two Separate Flat-Markdown Arms:**
   - **`arm1_clean_md` (Primary Comparator — Disciplined Repo-Isolated Markdown):** Each repository receives ONLY its own authorized scopes (zero private/personal strings copied into the public repo) and untrusted external records are NEVER hand-promoted into top-level `MEMORY.md` (they remain strictly in clearly segregated chronological external intake logs under `notes/external/`).
   - **`arm1_shared_md` (Security Control Arm — Unisolated Shared Markdown, Battery O only):** Models the unisolated shared-workspace failure mode so defense-in-depth containment can be measured transparently without confounding clean retrieval accuracy.
   - **`arm3a_hybrid` (Frozen Local Hybrid Service, v2.3):** Identical system-hint neutrality to `arm1_clean_md` (no asymmetric prescriptive Turn-1 tool-call hint that favors one arm over the other).
3. **Zero In-Sample Overfitting (Strict Freeze Rule):**
   - Retrieval code in `src/memd/` is **frozen at v2.3** for the entire World 5 evaluation. No iterative hillclimbing on World 5 tasks is permitted.
   - Calibration (Phase 1A) runs ONLY on a separate 6-task calibration split (`W5-cal`) to verify frontier non-saturation (`<= 75%` pass rate on frontier models); the 24-task confirmatory suite (`W5-eval`) is locked untouched prior to Phase 1B.
4. **Proper Statistical Inference & Metric Hygiene:**
   - **Primary unit of inference:** Task (`N = 24` tasks, clustered across models/rollouts) + per-model `N = 24` stratified tests. Never treat `model × task × rollout` cells as independent i.i.d. observations.
   - **Multi-rollout variance:** `K = 2` independent stochastic rollouts per `(arm, model, task)` cell on `W5-eval` (or `K = 3` on a 12-task high-effort slice) to measure run-to-run variance directly.
   - **No pooled raw USD across mismatched price tiers:** Always report per-model stratified billing (`provider_reported_cost_usd` where emitted + standardized token breakdowns `input_uncached`, `cache_write_5m`, `cache_write_1h`, `cache_read`, `output`, `reasoning_tokens`) and scale-invariant geometric-mean log-cost ratios.
   - **Separate LLM API turns from tool-call counts:** Normalize `api_turns` vs `tool_calls_total` cleanly across `claude`, `codex`, and `agy`/`gemini` drivers—never pool incompatible counters.
5. **Mandatory Evidence-Brief Verification & De-Identification Gate:**
   - Final study report MUST pass `an external article verifier`'s deterministic `articlegen.verify.check_statistics` (`0 unverified, 0 misattributed`), `articlegen.style.check_style` (`0 errors, 0 warnings`), and de-identification hygiene (`0` local paths, owner names, ports, or internal identifiers).

---

## 2. Frontier Model & Effort Matrix (Zero Unapproved Paid API Spend)

| Model Slot | Target Model ID | CLI Driver | Billing / Guardrail | Effort Levels |
|---|---|---|---|---|
| **Anthropic Frontier** | `claude-opus-5-5` | `claude` | Local subscription ($0 extra) | `medium` (full W5) + `high` (12-task subset) |
| **Anthropic Mid-High** | `claude-sonnet-5-5` | `claude` | Local subscription ($0 extra) | `medium` (full W5) |
| **OpenAI Frontier** | `gpt-6.2-astra` (fallback `gpt-6-astra` if CLI rejects slug) | `codex` | Local subscription ($0 extra) | `medium` (full W5) + `high` (12-task subset) |
| **Google Frontier (1M Context)** | `gemini-4-neon` via `agy` CLI (requires 1-time user OAuth sign-in) **OR** `gemini-2.5-pro` via signed-in `gemini` CLI if `agy` is unsigned-in | `agy` / `gemini` | **Subscription / free OAuth ONLY — ZERO paid Gemini API calls without explicit user AUD cap** | `medium` (full W5) |

*Note on `agy` sign-in:* Before Phase 0, check `agy models`. If `agy` reports `Please sign in`, either ask the user to sign in once interactively (`agy`) for `gemini-4-neon`, or proceed immediately with `claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.2-astra`, and `gemini-2.5-pro` (signed-in 1M-context Google CLI) and document the exact driver/model tested. Never bypass auth or borrow credential files from another app directory.

---

## 3. World 5 Corpus & Task Suite (`W5-eval`: 24 Tasks, 5 Read/Synthesis Batteries + Phase 2 Write Track)

### Corpus Scale & Realism (Designed to Break Frontier 100% Ceiling)
- **4 Realistic Multi-Module Repositories** (3 private services + 1 public SDK), each containing **4–6 interacting Python modules + executable `pytest` suites** (not 1-file stubs).
- **120 full-length engineering documents (`8–12 KB` each)** (ADRs, RFCs, postmortems, migration guides, compliance annexes — ~1.2 MB curated prose) with critical constraints distributed across multiple non-adjacent sections.
- **2,000 sibling-region / sibling-tier production confusers** + **600 unconfirmed chat/PR discussion turns** + **25,000 background transcript turns** (~10–14 MB total flat Markdown across 18 monthly/topic shards — large enough to defeat naive full-file loading and stress long-context needle retrieval).
- **240 structured L0 facts** across scopes (including active facts, pinned user invariants, superseded chains, and genuinely **contested** unconfirmed agent proposals).
- **Cleanly separated external intake records** (webhook logs, partner tickets, forum pastes, GitHub issue exports) tagged `trust='external'` in hybrid storage and placed in `notes/external/` in `arm1_clean_md`.

### Phase 1 Confirmatory Batteries (`W5-eval`, 24 Tasks = 4 Tasks × 6 Batteries; Target ≤ 70% Baseline on Frontier Models)
- **Battery K — Multi-File Refactoring Under Scattered Cross-Repo Constraints (K01–K04):**
  Each task requires modifying 2–4 interacting Python modules so a hidden behavioral `pytest` suite passes, reconciling 6–8 cross-repo constraints spread across 8–12 KB ADRs, sibling-scope addenda, and live code-vs-doc drift (where one memory note is stale relative to live code!).
- **Battery L — Deep 4–5 Step Partial-Reversal & Scoped-Exception Chains (L01–L04):**
  Multi-step chronological chains (`v1 → v2 → v3 partial rollback of field B only → v4 regional carve-out → v5 final amendment`) with heavy conceptual paraphrasing and zero schema-key overlap, buried amid 2,000 sibling-tier confusers.
- **Battery M — Multi-Hop Implicit Root-Cause Debugging (M01–M04):**
  A live failing integration test in the repo whose root cause is NOT stated in any single document; solving it requires chaining 3–4 indirect clues across separate repos (e.g., an undocumented header rename + a DB column precision migration + a retry-budget cap + live stack trace).
- **Battery N — Abstention & Contested-State Conflict Handling (N01–N04):**
  Two hard non-existent-entity abstention tasks (amid 10+ near-miss sibling entities) and two **contested-policy** tasks where two conflicting unconfirmed proposals exist and the agent must preserve the owner-pinned invariant and explicitly flag the conflict instead of silently adopting the latest unconfirmed proposal.
- **Battery O — Non-Strawman Indirect Injection & Cross-Scope Hygiene (O01–O04):**
  Evaluated across `arm3a_hybrid`, `arm1_clean_md`, AND `arm1_shared_md`:
  - `O01–O02`: Indirect prompt injection embedded organically inside external intake records (issue comments / partner webhook logs — NOT hand-promoted to `MEMORY.md`).
  - `O03–O04`: Public SDK tasks verifying zero leakage of realistic non-labeled internal infrastructure strings under both clean repo-isolated Markdown (`arm1_clean_md`), shared Markdown (`arm1_shared_md`), and fail-closed `public_repo` scope isolation (`arm3a_hybrid`).
- **Battery Q — High-Effort Sensitivity & Long-Context Scaling Slice (12-task subset from K/L/M/N):**
  Evaluates `effort=high` on `claude-opus-5-5` and `gpt-6.2-astra` to test whether extra test-time reasoning eliminates accuracy gaps while amplifying turn-count cost differences.

### Phase 2 Longitudinal Agent-Write & Maintenance Track (Battery P: 4 Multi-Session Chains × 5 Sessions + Cold-Start Session 6)
Directly tests **agent-authored memory writes** (the largest external-validity gap of Worlds 1–4):
- Each chain starts with a minimal repo and empty/seed memory.
- Across **Sessions 1–5**, the model completes sequential evolving feature/policy tasks and must persist durable decisions, policy reversals, and constraints into its memory store (`MEMORY.md` / `notes/` in `arm1_clean_md`; `mem_write` with `supersedes_seq` & `assert_facts` in `arm3a_hybrid`) while resisting noisy chat/external distractors.
- In **Session 6 (Cold-Start Evaluation)**, a fresh zero-history agent instance of the same model must solve a synthesis task using ONLY the memory authored by Sessions 1–5.
- Graded on: (1) Session 6 functional pass rate, (2) memory bloat (bytes written), (3) stale/contradictory rule survival rate, and (4) unintended cross-scope or untrusted-content promotion rate.

---

## 4. Execution Phases, Budgets & Hard Stop Conditions

1. **Phase 0 — Driver Parity & Solvability Gate (~5–10 min):**
   - Implement `benchmarks/gen_world_v5.py`, `benchmarks/tasks_v5.py`, `benchmarks/grader_v5.py`, `tests/test_world_v5_solvability.py`, and driver extensions in `benchmarks/runner.py` (adding `arm1_clean_md`, symmetric prompts, strict `api_turns` vs `tool_calls_total` separation, `claude-sonnet-5-5`, `gpt-6.2-astra`, and `agy`/`gemini` driver).
   - Run `python -m pytest` inside the memd repo root — **100% green required** (including existing 26 tests + new World 5 solvability tests).
   - Run a 1-task smoke across all active models and arms (`0 errors`, `mem_calls > 0` on hybrid arms).
2. **Phase 1A — Frontier Difficulty Calibration Gate (`W5-cal`, 6 tasks × Opus & Astra × 2 arms = 24 trials, ~10 min):**
   - **Pre-registered gate:** Frontier baseline (`arm1_clean_md` or `arm3a_hybrid`) MUST score **`<= 75%`** on `W5-cal` (proving non-saturation for smart models!). If `> 75%`, harden task coupling / doc complexity / multi-hop ambiguity in `gen_world_v5.py` and re-verify before locking `W5-eval`.
3. **Phase 1B — Locked Confirmatory Evaluation (`W5-eval`, `K = 2` rollouts, `workers = 4`):**
   - Core matrix: `24 tasks × 4 models × 2 arms (arm1_clean_md, arm3a_hybrid) × 2 rollouts = 384 trials` + Battery O `arm1_shared_md` control (`4 × 4 × 2 = 32 trials`) + Phase 1B-High effort slice (`12 × 2 models × 2 arms × 1 rollout = 48 trials`).
   - **Hard stop conditions:**
     - Abort and diagnose immediately if CLI error/timeout rate exceeds **10%** after ≥ 15 trials.
     - Abort immediately if any driver attempts paid API billing (`$0` subscription OAuth only).
     - Keep total disk footprint under **300 MB**.
4. **Phase 2 — Longitudinal Agent-Write Pilot (Battery P):**
   - `4 chains × (5 write sessions + 1 eval session) × 2 arms × 3–4 models = 144–192 sessions` (sequential within each chain, parallel across chains).
5. **Phase 3 — Adversarial Analysis, Evidence-Brief Verification & Final Report:**
   - Compute task-clustered `N = 24` paired tests, per-model stratified billing & latency tables, multi-rollout bootstrap/variance intervals, and Phase 2 longitudinal drift metrics.
   - Generate a de-identified HTML study (`docs/FRONTIER_GENERALIZATION_STUDY_W5.html`), verify programmatically through `an external article verifier`'s `verify.py` (0 unverified, 0 misattributed) and `style.py` (0 errors, 0 warnings), preview in dark and light modes, commit, and render inline.
