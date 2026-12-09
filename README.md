# memd

A local, zero-LLM memory daemon for coding agents, a workspace memory-audit skill, and the controlled research behind both.

- **Daemon (`src/memd/`):** SQLite WAL + FTS5 (Porter and trigram) + local `int8` `bge-small-en-v1.5` vectors behind an MCP Streamable HTTP server on loopback. Search uses no LLM calls and runs in about 10 ms on the benchmark corpora.
- **Skill (`skills/memory-audit/`):** A stdlib-only, read-only scanner that tells you whether your `CLAUDE.md` / `AGENTS.md` / `CONTEXT.md` / memory-server setup is helping or slowing your agent down, with opt-in fixes.
- **Evidence (`docs/study-archive/`):** Dated reports and raw JSON for every study: five synthetic benchmark worlds, retrieval hill-climbs v2.4 → v2.6, and a controlled bake-off against two other memory systems.

## Headline results (memd 0.2.6, untouched held-out splits)

All numbers use one shared encoder (`Xenova/bge-small-en-v1.5`, int8), zero search-time LLMs, and a locked **70% quality / 20% token cost / 10% latency** rubric. Tuning was done on DEV splits only. Each candidate was evaluated once on held-out.

| Benchmark | memd 0.2.5 | **memd 0.2.6** |
|---|---:|---:|
| 6-suite held-out total | 83.45 | **84.33** |
| Full 2,217-query + 21-probe total | 84.30 | **85.41** |
| LoCoMo, real dates (829 Q) | 59.61 | **62.78** |
| LongMemEval-S quality | 86.04 | **90.44** |
| Negation quality | 93.50 | **96.75** |
| World 4 adversarial multi-repo probes | 100 | **100** (0 leaks) |
| Synthetic 11-scope workflow stress (40 probes) | 87.5% pass | **100% pass / 100% Hit@1** (0 leaks) |
| Paired end-to-end QA with Claude Sonnet (34 trials)* | 19/34 | **24/34** |

\*Paired QA was measured on the v0.2.6 retrieval prototype that was then ported. The retrieval numbers above come from the shipped code.

On the 5-suite held-out composite, memd 0.2.6 scores 83.12 at ~190 tokens per result payload. A hybrid MMS v12.7 baseline scores 67.44 at ~895 tokens. Negative results are reported too. A Round 4 candidate lifted LoCoMo to 64.27 but regressed LongMemEval-S, so it was rejected. See [`docs/study-archive/INDEX.md`](docs/study-archive/INDEX.md) and the [v2.6 scientific report](docs/study-archive/2026-12-09_v2.5-to-v2.6-retrieval-hillclimb/V2.6_SCIENTIFIC_REPORT.html).

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra vectors --extra dev
uv run python -m pytest                       # 57 tests

uv run mem init                               # create DB + admin key under MEMD_HOME
uv run mem client my-agent --default-scope my-repo   # register an MCP client, writes <tokens-dir>/my-agent.token
uv run mem daemon --vectors --port 8795       # loopback Streamable HTTP MCP server
```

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

## License

MIT. See [LICENSE](LICENSE).
