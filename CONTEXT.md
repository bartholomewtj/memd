# memd (public)
Local zero-LLM MCP memory daemon + `memory-audit` skill + research evidence. Install/usage: `README.md`.

## Map
- `src/memd/`: storage (`schema.sql`, `db.py`, `state.py`), security (`auth.py`, `sanitize.py`, `sqltool.py`), retrieval (`search.py`, `temporal.py`, `context.py`, `vectors.py`), transport/CLI (`server.py`, `mcp_stdio_shim.py`, `cli.py`).
- `skills/memory-audit/`: stdlib-only audit skill + scanner. `benchmarks/`: synthetic `acme-*` worlds. `docs/study-archive/`: dated reports + JSON evidence. `tests/`.

## Rules
- Public repo: no private data, real transcripts, personal paths or secrets. Benchmarks stay 100% synthetic.
- Never hardcode `MEMD_HOME`, `MEMD_PORT`, or `MEMD_TOKENS_DIR`; trials run isolated (`MEMD_PORT=0`).
- Tests: `uv run python -m pytest`. Retrieval changes need DEV-only tuning and one held-out check, recorded in `docs/study-archive/`.
