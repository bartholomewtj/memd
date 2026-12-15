# memd

A local, zero-LLM memory daemon for coding agents, a workspace memory-audit skill, and the controlled research behind both.

- **Daemon (`src/memd/`):** SQLite WAL + FTS5 (Porter and trigram) + local `int8` `bge-small-en-v1.5` vectors, fused and then reranked by a local INT8 ONNX cross-encoder (`Alibaba-NLP/gte-reranker-modernbert-base`), behind an MCP Streamable HTTP server on loopback. Search makes no LLM or API calls.
- **Skill (`skills/memory-audit/`):** A stdlib-only, read-only scanner that tells you whether your `CLAUDE.md` / `AGENTS.md` / `CONTEXT.md` / memory-server setup is helping or slowing your agent down, with opt-in fixes.
- **Evidence (`docs/study-archive/`):** Dated reports and raw JSON for every study: five synthetic benchmark worlds, retrieval hill-climbs v2.4 → v2.9, and a controlled bake-off against two other memory systems.

## Headline results (memd 0.2.9, untouched held-out splits)

0.2.10 restructures the code only (long functions split into named stages); its search and read output is byte-identical to 0.2.9 on the determinism checks, so these scores stand.

Tuning was done on DEV splits only; each release was evaluated once on held-out data. The QA column uses a fixed 114-question held-out set answered by `gemini-4-neon` (high effort) reading memd's results.

| Measure | memd 0.2.6 | **memd 0.2.9** |
|---|---:|---:|
| Held-out 6-suite retrieval quality | 86.38 | **90.07** |
| LoCoMo, real dates (829 Q), quality | 62.78 | **66.14** |
| LongMemEval-S quality | 90.44 | **95.19** |
| World 4 adversarial multi-repo probes | 100 (0 leaks) | **100** (0 leaks) |
| Synthetic 11-scope workflow stress (40 probes) | 100% pass | **100% pass** (0 leaks) |
| End-to-end QA, 114 held-out questions | 80/114 | **91/114** (+12 / −1, p = 0.0034) |
| Mean result payload | 206.6 tokens | 251.5 tokens |
| Effective search latency | 10.2 ms | 253 ms |

The quality gain is bought with latency: the cross-encoder made search about 25× slower, so the locked 70% quality / 20% token cost / 10% latency composite that the earlier hill-climbs optimised fell from 84.33 to 79.63. Start the daemon with `--no-reranker` (or `MEMD_RERANKER=0`) for the Stage-1-only path when latency matters more than recall.

Against other systems (memd 0.2.5, same harness): on the 5-suite held-out composite memd scored 82.15 vs OMEGA 1.5.20's 68.07. On end-to-end conversational QA, Hindsight's write-time LLM fact extraction beat memd (84.0% vs 69.1%), at 47× memd's read latency, 7.1M tokens of ingestion and 4 retrieval leaks on 5 security probes (memd: 0; a small, memd-shaped probe set, so treat it as indicative).

Negative results are reported too: a Round 4 candidate lifted LoCoMo but regressed LongMemEval-S and was rejected, and 0.2.8's QA gain over 0.2.7 was not significant (p = 0.375). See [`docs/study-archive/INDEX.md`](docs/study-archive/INDEX.md) and the [v2.5 → v2.9 progress report](docs/study-archive/2026-12-13_v2.8-to-v2.9-zero-model-hillclimb/V2.5_TO_V2.9_PROGRESS_REPORT.html).

Write-up: [Tuning search for a coding-agent memory](https://bartholomewtj.github.io/posts/tuning-memd-retrieval.html) covers what moved these numbers, what it cost and how far other projects' published scores can be compared.

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra vectors --extra dev
uv run python -m pytest

uv run mem init                               # create DB + admin key under MEMD_HOME
uv run mem client my-agent --default-scope my-repo   # register an MCP client, writes <tokens-dir>/my-agent.token
uv run mem daemon --vectors --port 8795       # loopback Streamable HTTP MCP server
```

The first `--vectors` start downloads the `bge-small-en-v1.5` encoder and the cross-encoder's ONNX weights from Hugging Face into the local cache, and later starts load them from there. Add `--no-reranker` to skip the cross-encoder.

Point a stdio MCP host (Claude Code, Codex, and others) at the bundled proxy. It verifies the daemon's `instance_id` before sending the bearer token:

```bash
uv run mem-mcp --client my-agent
```

Default locations are `MEMD_HOME` (`%LOCALAPPDATA%\memd\default` on Windows, `~/.local/share/memd/default` elsewhere), `MEMD_TOKENS_DIR` (`~/.tokens/memd`) and `MEMD_SECRETS_DIR` (`~/.secrets/memd`). All three are overridable by flag or environment variable. Use `MEMD_PORT=0` and a scratch `MEMD_HOME` for isolated trials.

**MCP tools:** `mem_brief` (≤500-token verified fact brief), `mem_search` (batched hybrid search, up to 4 sub-queries), `mem_read`, `mem_facts`, `mem_write`, `mem_sql` (read-only, capped).

## Memory audit

```bash
python3 skills/memory-audit/scripts/audit_workspace.py /path/to/workspace --models claude-opus --effort high
python3 skills/memory-audit/scripts/audit_workspace.py /path/to/workspace --html-out audit.html
```

Or copy `skills/memory-audit/` into `~/.claude/skills/` or `~/.agents/skills/` and ask your agent to run `memory-audit`. See [`skills/memory-audit/README.md`](skills/memory-audit/README.md).

## Security model

- Loopback-only server with bearer tokens. Each client has a trust ceiling (`agent` / `external`). Only the owner CLI can pin or confirm facts.
- Scopes are `private`, `public_repo` or `global`. `public_repo` scopes are isolated fail-closed, so private memories never appear in their results.
- Content from untrusted sources (tool output, external mail, web) is tainted and cannot be asserted as verified fact.
- Passive transcript ingestion is read-only and skips blocked secret paths (`.env`, `.tokens`, `.secrets`, keys).

## Reproducing the benchmarks

`benchmarks/` holds the synthetic world generators and graders (`acme-*` scopes, 100% synthetic). Retrieval studies used public LoCoMo and LongMemEval-S data, which is not redistributed here. The archived JSON in `docs/study-archive/*/data/` holds every reported number.

## Development history

This repository is a de-identified export of a private development repository, which also keeps raw experiment logs and run data that are not redistributed. Each release lands here as one export commit, so the history moves in release-sized steps; the study archive above records what changed between releases and why.

## License

MIT. See [LICENSE](LICENSE).
