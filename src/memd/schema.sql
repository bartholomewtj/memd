-- memd schema (standard Python sqlite3, zero native extensions)

CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clients (
    id            TEXT PRIMARY KEY CHECK (
                      length(id) BETWEEN 2 AND 48
                      AND id NOT GLOB '*[^a-z0-9_-]*'
                  ),
    token_hash    BLOB,
    trust_ceiling TEXT NOT NULL CHECK (trust_ceiling IN ('external', 'agent', 'system_admin')),
    default_scope TEXT,
    can_write     INTEGER NOT NULL DEFAULT 1 CHECK (can_write IN (0, 1)),
    can_assert    INTEGER NOT NULL DEFAULT 1 CHECK (can_assert IN (0, 1)),
    revoked_at    TEXT,
    created_at    TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_clients_token ON clients(token_hash) WHERE token_hash IS NOT NULL;

CREATE TABLE IF NOT EXISTS scopes (
    scope        TEXT PRIMARY KEY CHECK (
                     length(scope) BETWEEN 2 AND 36
                     AND scope NOT GLOB '*[^a-z0-9_-]*'
                 ),
    description  TEXT NOT NULL,
    visibility   TEXT NOT NULL CHECK (visibility IN ('private', 'public_repo')),
    repo_root    TEXT,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT NOT NULL,
    scope           TEXT NOT NULL REFERENCES scopes(scope),
    client_id       TEXT NOT NULL REFERENCES clients(id),
    session_id      TEXT NOT NULL,
    trust           TEXT NOT NULL CHECK (trust IN ('external', 'agent_tainted', 'agent', 'user')),
    kind            TEXT NOT NULL CHECK (kind IN (
                        'note', 'decision', 'episode', 'turn', 'tool', 'doc',
                        'assert', 'pin', 'resolve', 'retract'
                    )),
    origin_role     TEXT,
    subject         TEXT CHECK (
                        subject IS NULL
                        OR (length(subject) BETWEEN 2 AND 64 AND subject NOT GLOB '*[^a-z0-9._-]*')
                    ),
    tags            TEXT NOT NULL DEFAULT '',
    source_uri      TEXT,
    source_offset   INTEGER,
    source_mtime_ms INTEGER,
    ingest_key      TEXT,
    parent_seq      INTEGER REFERENCES events(seq) ON DELETE CASCADE CHECK (parent_seq < seq),
    supersedes_seq  INTEGER REFERENCES events(seq) ON DELETE SET NULL CHECK (supersedes_seq < seq),
    body            TEXT NOT NULL CHECK (length(body) <= 16384),
    body_sha256     BLOB NOT NULL,
    redacted_at     TEXT,
    redacted_reason TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_scope_seq   ON events(scope, seq DESC) WHERE redacted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_events_session_seq ON events(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_subject     ON events(scope, subject, seq DESC) WHERE subject IS NOT NULL AND redacted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_events_supersedes  ON events(supersedes_seq) WHERE supersedes_seq IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_events_dedupe      ON events(scope, kind, trust, coalesce(subject, ''), body_sha256, ts DESC);
CREATE UNIQUE INDEX IF NOT EXISTS uq_events_ingest_key ON events(ingest_key) WHERE ingest_key IS NOT NULL;

CREATE TRIGGER IF NOT EXISTS trg_events_no_update BEFORE UPDATE ON events
WHEN coalesce((SELECT v FROM meta WHERE k = 'purge_mode'), '0') <> '1'
BEGIN
    SELECT RAISE(ABORT, 'events is append-only; use CLI mem redact/purge');
END;

CREATE TRIGGER IF NOT EXISTS trg_events_no_delete BEFORE DELETE ON events
WHEN coalesce((SELECT v FROM meta WHERE k = 'purge_mode'), '0') <> '1'
BEGIN
    SELECT RAISE(ABORT, 'events is append-only; use CLI mem purge');
END;

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    body, subject, tags,
    content='events',
    content_rowid='seq',
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE VIRTUAL TABLE IF NOT EXISTS events_tri USING fts5(
    body, subject, tags,
    content='events',
    content_rowid='seq',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS trg_events_ai AFTER INSERT ON events WHEN new.redacted_at IS NULL BEGIN
    INSERT INTO events_fts(rowid, body, subject, tags)
        VALUES (new.seq, new.body, coalesce(new.subject, ''), new.tags);
    INSERT INTO events_tri(rowid, body, subject, tags)
        VALUES (new.seq, new.body, coalesce(new.subject, ''), new.tags);
END;

CREATE TRIGGER IF NOT EXISTS trg_events_redact AFTER UPDATE OF redacted_at ON events
WHEN old.redacted_at IS NULL AND new.redacted_at IS NOT NULL BEGIN
    INSERT INTO events_fts(events_fts, rowid, body, subject, tags)
        VALUES ('delete', old.seq, old.body, coalesce(old.subject, ''), old.tags);
    INSERT INTO events_tri(events_tri, rowid, body, subject, tags)
        VALUES ('delete', old.seq, old.body, coalesce(old.subject, ''), old.tags);
END;

CREATE TRIGGER IF NOT EXISTS trg_events_ad AFTER DELETE ON events WHEN old.redacted_at IS NULL BEGIN
    INSERT INTO events_fts(events_fts, rowid, body, subject, tags)
        VALUES ('delete', old.seq, old.body, coalesce(old.subject, ''), old.tags);
    INSERT INTO events_tri(events_tri, rowid, body, subject, tags)
        VALUES ('delete', old.seq, old.body, coalesce(old.subject, ''), old.tags);
END;

CREATE TABLE IF NOT EXISTS event_supersessions (
    old_seq        INTEGER PRIMARY KEY REFERENCES events(seq) ON DELETE CASCADE,
    latest_seq     INTEGER NOT NULL REFERENCES events(seq) ON DELETE CASCADE,
    direct_new_seq INTEGER NOT NULL REFERENCES events(seq) ON DELETE CASCADE,
    updated_ts     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    scope         TEXT NOT NULL REFERENCES scopes(scope),
    key           TEXT NOT NULL CHECK (length(key) BETWEEN 2 AND 64 AND key NOT GLOB '*[^a-z0-9._-]*'),
    value_json    TEXT NOT NULL CHECK (length(value_json) <= 512),
    asserted_seq  INTEGER NOT NULL REFERENCES events(seq),
    trust_rank    INTEGER NOT NULL CHECK (trust_rank IN (2, 3)),
    status        TEXT NOT NULL CHECK (status IN ('active', 'contested')),
    contender_seq INTEGER REFERENCES events(seq),
    pinned        INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
    deleted_at_ts TEXT,
    updated_ts    TEXT NOT NULL,
    PRIMARY KEY (scope, key)
);

CREATE TABLE IF NOT EXISTS fact_history (
    assert_seq      INTEGER NOT NULL REFERENCES events(seq),
    scope           TEXT NOT NULL,
    key             TEXT NOT NULL,
    op              TEXT NOT NULL CHECK (op IN ('set', 'unset', 'add_item', 'remove_item', 'pin', 'unpin')),
    prev_value_json TEXT,
    new_value_json  TEXT,
    trust_rank      INTEGER NOT NULL,
    client_id       TEXT NOT NULL,
    ts              TEXT NOT NULL,
    PRIMARY KEY (assert_seq, scope, key)
);
CREATE INDEX IF NOT EXISTS idx_fact_history_key ON fact_history(scope, key, assert_seq DESC);

CREATE TABLE IF NOT EXISTS fact_proposals (
    assert_seq          INTEGER PRIMARY KEY REFERENCES events(seq),
    scope               TEXT NOT NULL,
    key                 TEXT NOT NULL,
    op                  TEXT NOT NULL CHECK (op IN ('set', 'unset', 'add_item', 'remove_item')),
    proposed_value_json TEXT,
    reason              TEXT,
    proposed_by         TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    created_ts          TEXT NOT NULL,
    resolved_seq        INTEGER REFERENCES events(seq),
    resolved_ts         TEXT
);
CREATE INDEX IF NOT EXISTS idx_fact_proposals_pending ON fact_proposals(status, created_ts) WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS auth_nonces (
    nonce_hash  BLOB PRIMARY KEY,
    action      TEXT NOT NULL CHECK (action IN ('confirm_proposal', 'reject_proposal', 'pin_fact', 'write_user')),
    target_ref  TEXT NOT NULL,
    expires_ts  TEXT NOT NULL,
    used_ts     TEXT
);

CREATE TABLE IF NOT EXISTS taint_latches (
    latch_key          TEXT PRIMARY KEY,
    first_external_seq INTEGER NOT NULL,
    latched_ts         TEXT NOT NULL,
    expires_ts         TEXT
);

CREATE TABLE IF NOT EXISTS purged_hashes (
    source_uri  TEXT NOT NULL,
    body_sha256 BLOB NOT NULL,
    purged_ts   TEXT NOT NULL,
    PRIMARY KEY (source_uri, body_sha256)
);

CREATE TABLE IF NOT EXISTS ingest_cursors (
    source_key   TEXT PRIMARY KEY,
    byte_offset  INTEGER NOT NULL DEFAULT 0,
    file_size    INTEGER NOT NULL DEFAULT 0,
    last_seq     INTEGER REFERENCES events(seq) ON DELETE SET NULL,
    updated_ts   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS event_vectors (
    seq      INTEGER PRIMARY KEY REFERENCES events(seq) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    dim      INTEGER NOT NULL,
    scale    REAL NOT NULL,
    vec_i8   BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS event_vector_chunks (
    seq        INTEGER NOT NULL REFERENCES events(seq) ON DELETE CASCADE,
    chunk_idx  INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end   INTEGER NOT NULL,
    model_id   TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    scale      REAL NOT NULL,
    vec_i8     BLOB NOT NULL,
    PRIMARY KEY (seq, chunk_idx)
);
CREATE INDEX IF NOT EXISTS idx_evc_model ON event_vector_chunks(model_id, seq);

CREATE VIEW IF NOT EXISTS v_scopes AS
    SELECT scope, description, visibility, repo_root, aliases_json FROM scopes;

CREATE VIEW IF NOT EXISTS v_facts AS
    SELECT scope, key, value_json, asserted_seq, trust_rank, status, contender_seq, pinned, updated_ts
    FROM facts WHERE deleted_at_ts IS NULL;

CREATE VIEW IF NOT EXISTS v_fact_history AS
    SELECT assert_seq, scope, key, op, prev_value_json, new_value_json, trust_rank, client_id, ts
    FROM fact_history;

CREATE VIEW IF NOT EXISTS v_events_trusted AS
    SELECT e.seq, e.ts, e.scope, e.client_id, e.session_id, e.trust, e.kind, e.origin_role,
           e.subject, e.tags, e.source_uri, e.parent_seq, e.supersedes_seq,
           s.latest_seq AS superseded_by_seq, e.body
    FROM events e
    LEFT JOIN event_supersessions s ON s.old_seq = e.seq
    WHERE e.trust IN ('agent', 'user') AND e.redacted_at IS NULL;

CREATE VIEW IF NOT EXISTS v_events_all AS
    SELECT e.seq, e.ts, e.scope, e.client_id, e.session_id, e.trust, e.kind, e.origin_role,
           e.subject, e.tags, e.source_uri, e.parent_seq, e.supersedes_seq,
           s.latest_seq AS superseded_by_seq,
           CASE WHEN e.trust = 'external' THEN '«external»' || e.body || '«/external»' ELSE e.body END AS body
    FROM events e
    LEFT JOIN event_supersessions s ON s.old_seq = e.seq
    WHERE e.redacted_at IS NULL;
