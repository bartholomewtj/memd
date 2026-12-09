# Current Facts (Keep Under ~500 Tokens)

> Live operational settings that change over time. Update rows in place when things change, and record *why* a rule changed in `DECISIONS.md`.

| Setting | Current Value | Last Checked | Notes |
|---|---|---|---|
| `deploy.target` | `<region / cluster>` | `YYYY-MM-DD` | Production deploy target |
| `release.window_utc` | `<HH:MM-HH:MM UTC>` | `YYYY-MM-DD` | Standard deploy window |
| `db.schema_version` | `<vN>` | `YYYY-MM-DD` | Latest migration applied |
| `ci.merge_gate` | `<local / hosted>` | `YYYY-MM-DD` | Required check before merge |

## Housekeeping Rules
- Keep each entry to one short line.
- Delete retired settings instead of leaving old values crossed out here.
