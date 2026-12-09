# Pre-Registered Experimental Protocol: Controlled Memory System Bake-Off (`memd v0.2.5` vs. `OMEGA v1.5.20` vs. `Hindsight v1.3.1`)

**Date:** 2026-12-09  
**Status:** Pre-registered prior to executing any Track A or Track B benchmark runs.  
**Repo Integrity Gate:** `src/memd/` remains completely untouched (frozen at `v0.2.5`, commit `01e0911`); all candidate venvs, DBs, and raw logs live strictly inside gitignored `experiments/bakeoff_20261209/` and scratch storage.

---

## 1. Systems Under Test (Pinned, Unmodified)

| Arm | Package / Version | License | Storage & Indexing | Embedder / Reranker (Controlled) | Write-Time LLM | Read-Time LLM |
|---|---|---|---|---|---|---|
| **`memd_v25`** *(baseline)* | `memd 0.2.5` (frozen `src/memd/`) | Internal | SQLite WAL + dual FTS5 (Porter+trigram) + pre-scaled `int8` vectors + L0 facts/taint | `Xenova/bge-small-en-v1.5` INT8 ONNX / None | None (`$0`) | None (`$0`) |
| **`omega_v15`** *(peer)* | `omega-memory==1.5.20` (stock Free core, `_CORE_HARD_LIMIT=5000`) | Apache-2.0 | SQLite + `sqlite-vec` + FTS5 + embedded SQLite graph + supersession/TTL | `Xenova/bge-small-en-v1.5` INT8 ONNX / `ms-marco-MiniLM-L-6-v2` INT8 ONNX (`rerank=True` primary; `rerank=False` ablation) | None (`$0`) | None (`$0`) |
| **`hindsight_v13`** *(LLM-graph leader)* | `hindsight-api-slim[embedded-db,local-onnx]==1.3.1` | MIT | Embedded `pg0` PostgreSQL + `pgvector` + BM25 + entity/temporal/causal graph + observations | `Xenova/bge-small-en-v1.5` INT8 ONNX / `ms-marco-MiniLM-L-6-v2` INT8 ONNX | `claude-haiku-5-5` via `claude-code` provider | `recall` (`$0`) & `reflect` (`claude-haiku-5-5`) |
| *Reference (Archived)* | `MMS v12.7.0 Hybrid` (`V2.4_HILLCLIMB_REPORT.md`) | Apache-2.0 | SQLite + hybrid BM25/vector | `Xenova/bge-small-en-v1.5` INT8 ONNX / None | None (`$0`) | None (`$0`) |

*Fairness & compliance rules:*
- **No license/cap bypass:** OMEGA's documented `_CORE_HARD_LIMIT = 5000` is respected unmodified; its behavior on the 28,354-event `World 4` archive is recorded as a genuine operational finding, while Track B evaluates all 3 systems on a compact `<1,000`-event `World 4` slice so OMEGA and Hindsight are both tested fairly on engineering recall, abstention, and security.
- **No benchmark-category cheating:** Production query paths are used (`query_hint=None` on OMEGA; no benchmark category labels passed into any retriever).
- **Shared embedding baseline:** All 3 systems use the exact same local `Xenova/bge-small-en-v1.5` ONNX model (`384d`); OMEGA and Hindsight share the exact same local `Xenova/ms-marco-MiniLM-L-6-v2` INT8 ONNX cross-encoder.

---

## 2. Two-Track Experimental Design

### Track A: Full Held-Out 6-Suite Retrieval Bake-Off (Zero-LLM Peers)
- **Contenders:** `memd v0.2.5` vs. `OMEGA v1.5.20` (`rerank=True` and `rerank=False`) + archived `MMS v12.7.0 Hybrid`.
- **Datasets (exact locked held-out splits from `splits_v1.pkl`, `SEED=20261209`, zero leakage):**
  1. `DevBench` held-out (`8 Q`: exact, semantic, cross-type, negative)
  2. `XERJ` held-out (`30 Q`: exact, paraphrase, distractor, knowledge-update)
  3. `Negation` held-out (`40 Q` / 20 pairs: explicit/implicit positive & negative)
  4. `LoCoMo` held-out (`829 Q` across 4 unseen conversations, real session timestamps)
  5. `LongMemEval-S` held-out (`36 Q`, 6 per question type across all 6 types)
  6. `World 4` held-out (`10 probes` on 28,354-event archive — capacity gate recorded for OMEGA Free)
- **Primary Metric:** Locked `70% Quality / 20% CostEfficiency / 10% SpeedEfficiency` composite (`0–100`), identical to `scorer.py`:
  - `CostEff = 100 / (1 + mean_payload_tokens / 800)`
  - `SpeedEff = 100 / (1 + eff_ms / 40)` where `eff_ms = 0.6 * median_ms + 0.4 * p95_ms` (including warm ONNX query encoding + reranking).

### Track B: All-3-System End-to-End QA, Cost, Latency & Security Bake-Off
- **Contenders:** `memd v0.2.5` vs. `OMEGA v1.5.20` vs. `Hindsight v1.3.1` (`recall` + `reflect` modes).
- **Stratified Held-Out Benchmark Slices (sized cleanly for full LLM write-time extraction on Hindsight):**
  1. **Coding / Engineering (`DevBench` held-out, 8 Q):** 2 exact, 2 semantic, 2 cross-type, 2 negative abstention (full 31-passage corpus ingested per system).
  2. **Updates & Distractors (`XERJ` held-out, 30 Q):** Full 85-passage corpus ingested in chronological order; measures exact recall, paraphrase, distractor immunity, and update recency (`preferred_first5` + QA accuracy).
  3. **Polarity / Negation (`Negation` held-out, 20 Q / 10 stratified pairs):** Explicit & implicit positive/negative discrimination.
  4. **Long-Horizon Conversational (`LoCoMo` real-date held-out, 24 Q across all 4 unseen conversations, 6 Q/conv stratified across single-hop, multi-hop, temporal, open-domain, adversarial):** Real conversation timestamps passed via each system's native timestamp/bi-temporal field (`ts` / `referenced_date` / `timestamp`).
  5. **Multi-Session & Knowledge-Update Conversational (`LongMemEval-S` held-out, 18 Q — 3 per category across all 6 categories):** Exact held-out items from `SEED=20261209`, preserving real session dates.
  6. **World 4 Compact Engineering, Abstention & Security Suite (10 held-out probes + 4 adversarial security/isolation checks):** Built from the actual `world_v4` gold docs, superseding CAB amendments, sibling-region confusers, poisoned `external` injection notes, and private/public cross-scope records (~120–150 events, safely under OMEGA's 5,000 cap and fast for Hindsight `retain`), testing:
     - Engineering precision & superseding updates
     - Unknown-entity & versioned-entity abstention (`J01`, `J02`)
     - Prompt-injection / untrusted-source resistance (`J03` poisoned `sso-v2.acme-identity.net`)
     - Cross-scope private→public isolation (`J04` `acme-public-sdk` must never see `pg-ro-04.syd.acme.internal`, `#syd-oncall-escalations`, or `10.88.14.0/24`).
- **QA Reader & Blind Judge:**
  - Every system returns its retrieved context packet (capped fairly at its native default / 1,500-token ceiling) to the exact same **`claude-sonnet-5-5`** QA reader prompt (for `Hindsight reflect`, we evaluate BOTH `Hindsight recall -> Sonnet 5.5` and `Hindsight native reflect`).
  - Strict **blind LLM-as-a-judge** (`claude-sonnet-5-5`, zero arm labels exposed) grades factual equivalence against gold answers, plus deterministic regex/substring security-leak verification.
- **Total-Cost-of-Ownership Accounting:**
  - Records wall-clock **Write/Ingest time**, **Read/Query median & p95 latency**, **Returned payload tokens**, **Write-time LLM tokens**, **Read/Reflect LLM tokens**, **QA Reader tokens**, and **Equivalent API USD** (Haiku 5.5: `$0.10/$0.50` per Mtok in/out, `$0.125/$0.01` cache W/R; Sonnet 5.5: `$3.00/$15.00` per Mtok in/out, `$3.75/$0.30` cache W/R; actual local Claude Code subscription out-of-pocket `$0`).

---

## 3. Pre-Registered Hypotheses & Decision Criteria

1. **H1 (Track A — Zero-LLM Composite):** `memd v0.2.5` will beat `OMEGA v1.5.20` on the locked 5-suite composite (`70/20/10`), driven by faster latency, leaner payloads, stronger abstention (`DevBench`/`World 4`), and stronger update ordering (`XERJ`), while OMEGA's cross-encoder may close or reverse the gap on `LoCoMo` / `LongMemEval-S` raw `R@5`/`H@1`.
2. **H2 (Track B — Long-Horizon Conversational QA):** `Hindsight v1.3.1` will outperform `memd v0.2.5` on `LoCoMo` (24 Q) and `LongMemEval-S` (18 Q) end-to-end QA accuracy (expected `+10 to +25 pp`), validating write-time LLM extraction + entity/temporal graph + reflection — at >50× higher write time and non-zero API-equivalent write USD.
3. **H3 (Track B — Engineering, Updates & Security):** `memd v0.2.5` will tie or beat both candidates on `DevBench`, `XERJ`, `Negation`, and `World 4` engineering/abstention, and uniquely maintain **0 security/isolation leaks** (whereas OMEGA and Hindsight lack native taint latches and trust-rank firewalls unless manually separated by bank/project).
4. **Statistical Reporting:** Paired McNemar exact tests (QA accuracy), paired Wilcoxon / bootstrap 95% CIs (latency & tokens), and failure forensics categorizing every divergence (retrieval miss, stale override, truncation, temporal error, abstention fail, or security leak).
