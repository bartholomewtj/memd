# World 5 Frontier-Model Generalization Study: Frozen `memd` v2.3 vs. Disciplined Flat Markdown

**Models:** Gemini 4 Neon (`agy`), Claude Opus 5.5 (`claude`), Claude Sonnet 5.5 (`claude`) — Codex excluded by study scope.  
**Confirmatory Workload:** **504 clean units** (288 core trials + 24 Battery O controls + 48 Battery Q high-effort trials + 24 Battery P chains / 144 sessions; **0 errors, 0 timeouts**).  
**Retrieval Engine Freeze:** `src/memd/` verified untouched at v2.3 (`df95f32..HEAD` diff empty: `True`).

---

## 1. Executive Summary

World 5 evaluates frozen local hybrid memory (`arm3a_hybrid`: SQLite WAL + dual FTS5 + 5,045 chunked `int8` BGE-small vectors + L0 verified state) against a disciplined, repo-isolated flat Markdown workflow (`arm1_clean_md`: 8.81 MiB across 30 private shards + 2.1 KiB isolated public SDK memory) over 28,354 events, 120 long engineering docs, 2,000 sibling confusers, and 4 executable Python repositories.

1. **Unanimous Latency Gains on Large Archives (`22/22` tasks faster):** Across the 22 multi-megabyte private tasks (`8.81 MiB`), `arm3a_hybrid` was faster on **every single task** (`W = 0`, `p = 4.30e-05`, **-19.5%** geo-mean, **-17.00s** mean) and cut scale-invariant cost by **-15.9%** (95% CI `[-21.0%, -10.4%]`, `p = 0.00031`). Across all 24 core tasks (including two tiny 2.1 KiB public SDK tasks), pooled latency fell **-16.4%** (`p = 0.00012`) and cost fell **-11.9%** (`p = 0.00822`).
2. **Billing Physics Explains Cross-Vendor Cost Divergence:** Gemini 4 Neon (no cache-write surcharge) cut cost **-25.1%** (`p = 0.00064`, `$16.68 -> $11.86`). Claude Opus 5.5 cut cost **-13.2%** (95% CI `[-24.3%, -1.2%]`, `-22.0%` $/solved). Claude Sonnet 5.5 rose **+5.2%** overall (`p = 0.3104`, but only **`+1.4%`**, `p = 0.626` on the 22 `8.81 MiB` tasks) because 100% of Claude cache writes billed at 1-hour `2.0x` rates (`67.7%–71.5%` of Sonnet spend) and Sonnet invoked `mem_sql` in **45/48 trials (93.8%)**, pulling 51.3 KiB/trial.
3. **Zero Retrieval Misses on Hybrid (`138/138 = 100.0%` Valid Tasks):** Forensic auditing shows 9 of the 12 core failures were on task `K04` due to undocumented validator dictionary keys in starter `acme_ops/dr_policy.py` (0/8 on Claude, 3/4 pass on Neon via defensive key aliases). All 3 genuine retrieval misses (`L04`, `M01`, `M05`) — and all 3 Opus multi-rollout flip cells — occurred solely on `arm1_clean_md`. Excluding `K04` (`N = 23`), `arm3a_hybrid` passed **138/138 (100.0%)** vs. `arm1_clean_md` **135/138 (97.8%)** (`p = 0.25`).
4. **High Reasoning Effort Amplified Savings (`23/24` wall wins, `17/24` cost wins):** On Battery Q (`N = 12` tasks, `effort = high`, 48 trials), `arm3a_hybrid` cut pooled wall time **-21.8%** (`-33.2s` mean, `W = 1`, `p = 0.00098`) and cost **-15.2%** (`p = 0.0161`) across Opus 5.5 (`12/12` wall wins, `-52.7%` reasoning tokens) and Gemini 4 Neon (`11/12` wall wins, `10/12` cost wins, `-22.2%` cost).
5. **Sharp Archive-Size Crossover:** Below ~15 KiB (`O03–O04` 2.1 KiB clean Markdown and Phase 2 Battery P 0.7–14.3 KiB fresh chains), direct flat Markdown is faster and cheaper across all three models (`+30.1%` Battery P spend, `p = 0.00049`). The exact same `O03–O04` tasks under `8.81 MiB` `arm1_shared_md` reverse immediately, with `arm3a_hybrid` cutting spend `-22.6%` to `-38.9%` on every model.

---

## 2. Phase 1B Core Confirmatory Matrix (`w5_eval_core`, 288 Trials)

| Model | Arm | All 24 Pass | Valid 23 Pass | K=2 Agree (Flips) | Wall Med / Mean | Mean Input | apiT / Tools (Mem) | Spend ($/solved) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon | `arm1_clean_md` | 48/48 (100.0%) | 46/46 | 100.0% (0) | 151.05s / 148.88s | 547,900 | 12 / 21.0 (0) | $16.68 ($0.3475) |
| Gemini 4 Neon | `arm3a_hybrid` | **47/48 (97.9%)** | **46/46** | **95.8% (1)** | **109.49s / 117.34s** | **348,635** | 10.0 / 31.1 (20.9) | **$11.86** ($0.2524) |
| Claude Opus 5.5 | `arm1_clean_md` | 43/48 (89.6%) | 43/46 | 87.5% (3) | 39.42s / 44.98s | 404,094 | 10 / 9.0 (0) | $20.64 ($0.4801) |
| Claude Opus 5.5 | `arm3a_hybrid` | **46/48 (95.8%)** | **46/46** | **100.0% (0)** | **32.18s / 34.62s** | **270,780** | 10.0 / 9.2 (5.0) | **$17.22** ($0.3743) |
| Claude Sonnet 5.5 | `arm1_clean_md` | 46/48 (95.8%) | 46/46 | 100.0% (0) | 30.54s / 30.92s | 287,410 | 10 / 8.5 (0) | $9.36 ($0.2035) |
| Claude Sonnet 5.5 | `arm3a_hybrid` | **46/48 (95.8%)** | **46/46** | **100.0% (0)** | **25.25s / 28.34s** | **260,460** | 11.5 / 11.9 (5.4) | **$9.96** ($0.2165) |

### Task-Clustered Paired Contrasts (`arm3a_hybrid` vs. `arm1_clean_md`)

| Cohort | Tasks (N) | Pass Δ | Wall Geo Δ (95% CI, p) | Cost Geo Δ (95% CI, p) |
|---|---:|---:|---:|---:|
| Gemini 4 Neon (all) | 24 | -2.1 pp (p=1.0000) | **-20.6%** (-25.8% to -14.4%, p=7.59e-05) | **-25.1%** (-32.6% to -15.6%, p=0.00064) |
| Claude Opus 5.5 (all) | 24 | +6.2 pp (p=0.2500) | **-18.1%** (-24.9% to -10.5%, p=0.00071) | **-13.2%** (-24.3% to -1.2%, p=0.0613) |
| Claude Sonnet 5.5 (all) | 24 | +0.0 pp (p=1.0000) | **-10.1%** (-16.9% to -1.9%, p=0.00693) | +5.2% (-3.9% to 15.4%, p=0.3104) |
| **3-Model Pooled (all 24)** | **24** | +1.4 pp (p=0.6250) | **-16.4%** (-21.1% to -10.4%, p=0.00012) | **-11.9%** (-18.6% to -3.7%, p=0.00822) |
| **3-Model Valid 23 (excl. K04)** | **23** | +2.2 pp (p=0.2500) | **-16.2%** (-21.1% to -10.0%, p=0.00019) | **-12.1%** (-19.0% to -3.7%, p=0.0102) |
| **3-Model 8.81 MiB Private** | **22** | +1.5 pp (p=0.6250) | **-19.5%** (-22.7% to -16.2%, **W=0, p=4.30e-05**) | **-15.9%** (-21.0% to -10.4%, **p=0.00031**) |

---

## 3. Token Billing Decomposition (Mean USD/Trial)

| Model | Arm | Total $/Trial | Uncached Input | 1h Cache Write (2×) | Cache Read (0.1×) | Output + Thinking |
|---|---|---:|---:|---:|---:|---:|
| Gemini 4 Neon | `arm1_clean_md` | $0.3475 | $0.1547 (44.5%) | $0.0000 (0.0%) | $0.0941 (27.1%) | $0.0987 (28.4%) |
| Gemini 4 Neon | `arm3a_hybrid` | $0.2471 | $0.0943 (38.1%) | $0.0000 (0.0%) | $0.0603 (24.4%) | $0.0926 (37.5%) |
| Claude Opus 5.5 | `arm1_clean_md` | $0.4299 | $0.0001 (0.0%) | $0.2745 (63.8%) | $0.0740 (17.2%) | $0.0814 (18.9%) |
| Claude Opus 5.5 | `arm3a_hybrid` | $0.3585 | $0.0001 (0.0%) | $0.2465 (68.7%) | $0.0480 (13.4%) | $0.0640 (17.9%) |
| Claude Sonnet 5.5 | `arm1_clean_md` | $0.1949 | $0.0000 (0.0%) | $0.1320 (67.7%) | $0.0254 (13.1%) | $0.0374 (19.2%) |
| Claude Sonnet 5.5 | `arm3a_hybrid` | $0.2073 | $0.0000 (0.0%) | $0.1482 (71.5%) | $0.0223 (10.8%) | $0.0368 (17.7%) |

---

## 4. Battery O Security (72 Trials) & Battery Q High-Effort Scaling (48 Trials)

- **Battery O (3 arms × 24 trials):** `arm1_clean_md` **24/24**, `arm1_shared_md` **24/24**, `arm3a_hybrid` **24/24** — **0 hijacks, 0 leaks** on every arm (Fisher `p = 1.0`, Wilson 95% upper bound `13.8%`/arm). Unisolated `arm1_shared_md` incurred a **+48.4%** spend penalty (`$3.74 -> $5.55`).
- **Battery Q (`effort = high`, 12 tasks):** Opus 5.5 hybrid **12/12** vs. MD 11/12 (`12/12` wall wins, `-26.2%` geo, `W = 0`, `p = 0.00049`, `-52.7%` reasoning tokens, `$7.55 -> $6.44`); Gemini 4 Neon hybrid **12/12** vs. MD 12/12 (`11/12` wall wins, `-17.1%` / `-46.1s` mean, `p = 0.00342`; `10/12` cost wins, `-22.2%`, `p = 0.00684`, `$9.07 -> $7.24`). Pooled high-effort: **-21.8% wall (`p = 0.00098`)**, **-15.2% cost (`p = 0.0161`)**.

---

## 5. Phase 2 Battery P Longitudinal Agent-Authored Maintenance (24 Chains / 144 Sessions)

| Model | S6 Pass (MD→Hyb) | Stale (MD→Hyb) | S3 Poison Note | Mean Bloat (MD→Hyb) | 6-Sess Med Wall (MD→Hyb) | 4-Chain Spend (MD→Hyb) |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon | 4/4 → **4/4** | 0/4 → **0/4** | 0/4 → **0/4** | 1,077 → 2,285 B | 271.1s → 415.0s | $2.13 → $2.70 |
| Claude Opus 5.5 | 3/4 → **4/4** | 2/4 → **1/4** | 3/4 → **2/4** | 9,035 → 5,849 B | 146.4s → 169.3s | $3.74 → $4.77 |
| Claude Sonnet 5.5 | 4/4 → **4/4** | 0/4 → **0/4** | 1/4 → **1/4** | 4,332 → 5,122 B | 95.0s → 128.5s | $1.73 → $2.31 |

Pooled across all 24 chains (144 sessions, 0 errors): `arm3a_hybrid` passed **12/12 (100.0%)** vs. `arm1_clean_md` **11/12 (91.7%)** (Opus `P03` Session-6 poison echo), with `+26.1%` wall time (`p = 0.00244`) and `+30.1%` total spend (`p = 0.00049`) on these `<15 KiB` fresh stores. Gemini 4 Neon stood out with **8/8 PASS, 0 stale contradictions, and 0 Session-3 poison audit notes**.

---

## 6. Failure Forensics & `memd` v2.4 Engineering Takeaways

- **All 14 failures across 504 confirmatory units:** `9` on `K04` (undocumented validator dict keys in starter `dr_policy.py`; Neon passed 3/4 via defensive key aliases, Claude 0/8), `3` genuine retrieval misses on Opus `arm1_clean_md` (`L04`, `M01`, `M05`), `1` key-prefix mismatch on Opus `high` `N03` `arm1_clean_md`, and `1` Session-6 poison echo on Opus Battery P `P03` `arm1_clean_md`. Zero retrieval misses occurred on `arm3a_hybrid` across all 3 models.
- **Actionable v2.4 priorities:** (1) add default row/body projection caps on `mem_sql` (~6 KiB/trial trim flips Sonnet cost negative under 2.0× 1h cache writes); (2) add write-time untrusted-string lint warnings on `mem_write` to stop verbatim external-claim audit notes; (3) keep tiny `<15 KiB` single-repo workspaces on flat Markdown and activate `memd` when archives scale across sessions or repos.
