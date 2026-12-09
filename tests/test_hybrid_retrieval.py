"""Hybrid retrieval, abstention guards, extractive snippets, temporal scoring, vector cache, pagination, and SQL caps unit tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from memd.auth import AuthPrincipal, authenticate_mcp_bearer, is_tainted, latch_taint
from memd.config import load_config
from memd.db import Database, init_db, register_client
from memd.search import _make_extractive_snippet, search_memory
from memd.sqltool import MAX_SQL_BODY_PREVIEW_CHARS, MAX_SQL_PAYLOAD_BYTES, SqlSandbox
from memd.state import purge_events, redact_event, write_event_and_assertions
from memd.temporal import (
    extract_exact_dates,
    extract_query_time_targets,
    resolve_relative_dates,
    score_exact_day_match,
)
from memd.vectors import VectorIndex, l2_normalize


def _setup(tmp_path: Path) -> tuple[Database, AuthPrincipal]:
    cfg = load_config(home=tmp_path / "home", tokens_dir=tmp_path / "tok", secrets_dir=tmp_path / "sec")
    init_db(
        cfg,
        extra_scopes=[
            ("acme-api", "API", "private", None, "[]"),
            ("acme-public-sdk", "Public SDK", "public_repo", None, "[]"),
        ],
    )
    db = Database(cfg)
    db.open()
    admin = AuthPrincipal("cli-admin", "user", "acme-api", True, True, "sess-admin", is_admin=True)
    return db, admin


class _ConeEmbedder:
    """Deterministic embedder with a realistic narrow isotropic cone (baseline cosine ~0.64)."""

    model_id = "cone-test-v1"
    dim = 16
    min_cosine = 0.58
    abstention_cosine = 0.60

    def _vec(self, text: str) -> np.ndarray:
        t = text.lower()
        v = np.zeros(self.dim, dtype=np.float32)
        # Shared isotropic cone axis so unrelated texts share ~0.62 cosine (> 0.60 floor, < 0.65 bypass)
        v[0] = 0.76
        matched = False
        if "gateway" in t or "timeout" in t:
            v[1] += 1.0
            matched = True
        if "restaurant" in t or "dining" in t or "seafood" in t or "food" in t:
            v[2] += 1.0
            matched = True
        if "redis" in t or "failover" in t:
            v[3] += 1.0
            matched = True
        if "postgres" in t or "replica" in t:
            v[4] += 1.0
            matched = True
        if "secret" in t or "canary" in t:
            v[5] += 1.0
            matched = True
        if "purge" in t or "ephemeral" in t:
            v[6] += 1.0
            matched = True
        if "oauth" in t or "pkce" in t or "mobile" in t or "sdk" in t:
            v[8] += 1.0
            matched = True
        if "camping" in t or "park" in t or "hike" in t or "trail" in t:
            v[9] += 1.0
            matched = True
        if "quantum" in t or "cryostat" in t or "hyperion" in t or "alpha" in t:
            # Distinct orthogonal axis -> shares ONLY v[0] (~0.62 cosine) with background notes
            v[7] = 0.60
            return l2_normalize(v)
        if not matched:
            # Spread routine background notes smoothly across dims 10..15
            h = sum(ord(ch) for ch in t) % 6
            v[10 + h] += 0.55
        return l2_normalize(v)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(x) for x in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def test_soft_session_cap_curated_vs_turns(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        p_bulk = AuthPrincipal("cli-admin", "user", "acme-api", True, True, "sess-single-bulk", is_admin=True)
        note_seqs = []
        for idx, svc in enumerate(("auth", "billing", "ledger", "gateway", "webhook")):
            w = write_event_and_assertions(
                db,
                p_bulk,
                body=f"Canary deployment runbook checklist item {idx} for {svc} microservice healthcheck",
                scope="acme-api",
                kind="note",
                subject=f"deploy.{svc}",
            )
            note_seqs.append(w["seq"])

        res_notes = search_memory(
            db, admin, query="canary deployment runbook checklist microservice", scope="acme-api", limit=5
        )
        assert res_notes["abstained"] is False
        # Curated notes in a single session are NOT hard-capped at 2
        assert len(res_notes["hits"]) >= 4

        with db.write_tx() as conn:
            for idx, topic in enumerate(("alpha", "bravo", "charlie", "delta", "echo")):
                body = f"Chat turn {idx} troubleshooting kafka consumer lag spike on partition {topic}"
                conn.execute(
                    """
                    INSERT INTO events(ts, scope, client_id, session_id, trust, kind, body, body_sha256)
                    VALUES (?, 'acme-api', 'cli-admin', 'sess-chat-burst', 'agent', 'turn', ?, ?)
                    """,
                    (f"2026-03-01T00:0{idx}:00.000000Z", body, hashlib.sha256(body.encode("utf-8")).digest()),
                )

        # Chat turns cap at 2 in primary hits on page 1, and emit truncated=True + next_cursor so remaining turns are reachable
        p1 = search_memory(
            db, admin, query="troubleshooting kafka consumer lag spike", scope="acme-api", kinds=["turn"], limit=5
        )
        assert len(p1["hits"]) == 2
        assert p1["truncated"] is True
        assert "next_cursor" in p1

        p2 = search_memory(
            db,
            admin,
            query="troubleshooting kafka consumer lag spike",
            scope="acme-api",
            kinds=["turn"],
            limit=5,
            cursor=p1["next_cursor"],
        )
        assert len(p2["hits"]) == 3
        assert {h["seq"] for h in p1["hits"]}.isdisjoint({h["seq"] for h in p2["hits"]})
        assert p2["truncated"] is False
    finally:
        db.close()


def test_implicit_update_cue_gated_and_historical_guard(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        # v1 (older) matches the query directly; v2 (newer) has an explicit update cue but NO supersedes_seq
        w_old = write_event_and_assertions(
            db,
            admin,
            body="Production API gateway timeout threshold is 30 seconds for upstream requests.",
            scope="acme-api",
            kind="note",
            ts_override="2026-01-01T10:00:00.000000Z",
        )
        w_new = write_event_and_assertions(
            db,
            admin,
            body="Change: gateway timeout threshold updated to 45 seconds instead of 30 seconds.",
            scope="acme-api",
            kind="note",
            ts_override="2026-02-01T10:00:00.000000Z",
        )
        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        # Current-value question promotes newer cue-bearing update ahead of older record
        res_now = search_memory(
            db, admin, query="production API gateway timeout threshold upstream", scope="acme-api", vector_index=vi
        )
        assert res_now["abstained"] is False
        assert res_now["hits"][0]["seq"] == w_new["seq"]

        # Historical question must NOT force newer update ahead of older original record
        res_hist = search_memory(
            db,
            admin,
            query="What was the production API gateway timeout threshold originally for upstream requests?",
            scope="acme-api",
            vector_index=vi,
        )
        assert res_hist["abstained"] is False
        assert res_hist["hits"][0]["seq"] == w_old["seq"]
    finally:
        db.close()


def test_calibrated_zscore_abstention_and_missing_entity_guard(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        # Seed >= 20 background notes so corpus n >= 15 triggers calibrated z-score abstention
        for i in range(20):
            write_event_and_assertions(
                db,
                admin,
                body=f"Operational log entry {i} covering routine cluster telemetry heartbeat metrics batch-{i}.",
                scope="acme-api",
                kind="note",
                subject=f"ops.telemetry_{i}",
            )
        pref = write_event_and_assertions(
            db,
            admin,
            body="User dining preference: loves coastal seafood restaurants with outdoor patios.",
            scope="acme-api",
            kind="note",
            subject="pref.dining",
        )

        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        # 1. Unrelated query must abstain despite narrow-cone baseline cosine > 0.60
        res_unrel = search_memory(
            db, admin, query="quantum superconducting qubit cryostat recipes", scope="acme-api", vector_index=vi
        )
        assert res_unrel["abstained"] is True
        assert res_unrel["hits"] == []

        # 2. Missing distinctive proper noun ("Hyperion") must abstain even if other words overlap
        res_missing = search_memory(
            db,
            admin,
            query="What are the operational telemetry metrics for Project Hyperion?",
            scope="acme-api",
            vector_index=vi,
        )
        assert res_missing["abstained"] is True
        assert res_missing["hits"] == []

        # 3. Recommendation query mentioning an unseen destination ("Miami") must NOT false-abstain
        res_rec = search_memory(
            db,
            admin,
            query="Can you suggest dining restaurants for my upcoming trip to Miami?",
            scope="acme-api",
            vector_index=vi,
        )
        assert res_rec["abstained"] is False
        assert res_rec["hits"][0]["seq"] == pref["seq"]
    finally:
        db.close()


def test_vector_index_auto_invalidation_on_redact_purge_and_public_isolation(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        w_sec = write_event_and_assertions(
            db, admin, body="Sensitive private secret canary token handling protocol", scope="acme-api", kind="note"
        )
        w_prg = write_event_and_assertions(
            db, admin, body="Ephemeral purgeable staging deployment checklist", scope="acme-api", kind="note"
        )
        w_pub = write_event_and_assertions(
            db, admin, body="Public SDK retry policy documentation", scope="acme-public-sdk", kind="doc"
        )

        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        # Verify public_repo isolation strictly holds under VectorIndex.search_fast
        tok_pub, _ = register_client(db, "pub-cli", trust_ceiling="agent", default_scope="acme-public-sdk")
        p_pub = authenticate_mcp_bearer(db, tok_pub, conversation_id="pub-s1")
        assert p_pub is not None
        r_pub_leak = search_memory(db, p_pub, query="secret canary token handling", vector_index=vi)
        assert r_pub_leak["hits"] == []
        r_pub_ok = search_memory(db, p_pub, query="SDK retry policy", vector_index=vi)
        assert r_pub_ok["hits"][0]["seq"] == w_pub["seq"]

        # Redact directly in DB WITHOUT calling vi.load_from_db(): search_fast must auto-reload & hide it!
        redact_event(db, w_sec["seq"], "security redact")
        r_after_redact = search_memory(
            db, admin, query="secret canary token handling", scope="acme-api", vector_index=vi
        )
        assert all(h["seq"] != w_sec["seq"] for h in r_after_redact["hits"])

        # Purge directly in DB WITHOUT calling vi.load_from_db(): search_fast must auto-reload & hide it!
        purge_events(db, [w_prg["seq"]])
        r_after_purge = search_memory(
            db, admin, query="ephemeral purgeable staging checklist", scope="acme-api", vector_index=vi
        )
        assert all(h["seq"] != w_prg["seq"] for h in r_after_purge["hits"])
    finally:
        db.close()


def test_submodular_multihop_coverage_and_monotonic_pagination(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        # Three notes about redis failover + one note about postgres replica
        for i in range(3):
            write_event_and_assertions(
                db,
                admin,
                body=f"Redis sentinel failover runbook part {i}: redis failover quorum promotes sentinel leader.",
                scope="acme-api",
                kind="note",
                subject=f"redis.part_{i}",
            )
        w_pg = write_event_and_assertions(
            db,
            admin,
            body="Postgres standby replica promotion playbook for regional outage recovery.",
            scope="acme-api",
            kind="note",
            subject="postgres.replica",
        )
        write_event_and_assertions(
            db,
            admin,
            body="Redis cluster backup snapshot verification notes.",
            scope="acme-api",
            kind="note",
            subject="redis.backup",
        )

        # Multi-hop query covering both redis failover AND postgres replica
        res = search_memory(
            db, admin, query="redis failover postgres replica promotion", scope="acme-api", limit=5
        )
        assert res["abstained"] is False
        top2_seqs = [h["seq"] for h in res["hits"][:2]]
        assert w_pg["seq"] in top2_seqs

        # Multi-page cursor pagination over 5 evenly matching notes (zero duplicates, full coverage)
        pag_seqs = []
        for region in ("sydney", "tokyo", "london", "frankfurt", "singapore"):
            wp = write_event_and_assertions(
                db,
                admin,
                body=f"Canary bluegreen rollout guide for {region} edge cluster verification.",
                scope="acme-api",
                kind="note",
                subject=f"rollout.{region}",
            )
            pag_seqs.append(wp["seq"])

        seen: list[int] = []
        cursor: str | None = None
        for _ in range(5):
            page = search_memory(
                db,
                admin,
                query="canary bluegreen rollout edge cluster verification",
                scope="acme-api",
                limit=2,
                cursor=cursor,
            )
            page_seqs = [h["seq"] for h in page["hits"]]
            assert set(page_seqs).isdisjoint(seen)
            seen.extend(page_seqs)
            if not page["truncated"] or "next_cursor" not in page:
                break
            cursor = page["next_cursor"]
        assert set(pag_seqs).issubset(set(seen))
    finally:
        db.close()


def test_compact_hit_fields_preserves_epistemic_tags(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        tok_ag, _ = register_client(db, "ag-compact", trust_ceiling="agent", default_scope="acme-api")
        p_ag = authenticate_mcp_bearer(db, tok_ag, conversation_id="conv-compact")
        assert p_ag is not None

        w_agent = write_event_and_assertions(
            db, p_ag, body="Agent note about compact zebra serialization", scope="acme-api", kind="note"
        )
        w_user = write_event_and_assertions(
            db, admin, body="User verified note about compact zebra policy", scope="acme-api", kind="note"
        )
        w_ext = write_event_and_assertions(
            db,
            p_ag,
            body="External untrusted snippet about compact zebra import",
            scope="acme-api",
            kind="note",
            trust_downgrade="external",
        )

        res = search_memory(
            db, p_ag, query="compact zebra", scope="acme-api", include_untrusted=True, limit=5
        )
        by_seq = {h["seq"]: h for h in res["hits"]}

        # Agent hit omits redundant ts, trust, epistemic_tag, and non-temporal date
        h_ag = by_seq[w_agent["seq"]]
        assert "ts" not in h_ag
        assert "date" not in h_ag
        assert "trust" not in h_ag
        assert "epistemic_tag" not in h_ag
        assert "age" in h_ag

        # User hit explicitly preserves trust + USER_VERIFIED
        h_u = by_seq[w_user["seq"]]
        assert h_u["trust"] == "user"
        assert h_u["epistemic_tag"] == "USER_VERIFIED"

        # External hit preserves UNTRUSTED_EXTERNAL, wraps snippet, and latches session taint
        h_ext = by_seq[w_ext["seq"]]
        assert h_ext["trust"] == "external"
        assert h_ext["epistemic_tag"] == "UNTRUSTED_EXTERNAL"
        assert isinstance(h_ext["snippet"], dict) and "untrusted" in h_ext["snippet"]
        assert is_tainted(db, p_ag) is True
    finally:
        db.close()


def test_mem_sql_payload_and_body_preview_caps(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    sandbox = SqlSandbox(db)
    try:
        long_text = "A" * 1200
        for i in range(35):
            write_event_and_assertions(
                db, admin, body=f"Record-{i:02d}: {long_text}", scope="acme-api", kind="note"
            )

        # Default call caps rows <= 25, payload <= 10 KiB, and previews `body` at 500 chars
        res = sandbox.execute(admin, "SELECT seq, body FROM v_events_trusted ORDER BY seq ASC")
        assert res["truncated"] is True
        assert 1 <= len(res["rows"]) <= 25
        payload_bytes = len(json.dumps(res["rows"], ensure_ascii=False).encode("utf-8"))
        assert payload_bytes <= MAX_SQL_PAYLOAD_BYTES
        first_body = res["rows"][0][1]
        assert "… [truncated; use mem_read or substr()]" in first_body
        assert len(first_body) <= MAX_SQL_BODY_PREVIEW_CHARS + 50

        # Explicit substr() alias bypasses body preview truncation cleanly
        res_sub = sandbox.execute(
            admin, "SELECT seq, substr(body, 1, 900) AS excerpt FROM v_events_trusted ORDER BY seq ASC LIMIT 1"
        )
        assert len(res_sub["rows"]) == 1
        assert len(res_sub["rows"][0][1]) == 900
        assert "truncated" not in res_sub["rows"][0][1]

        # Explicit max_rows=50 on narrow query still returns all 35 rows untruncated
        res_narrow = sandbox.execute(
            admin, "SELECT seq FROM v_events_trusted ORDER BY seq ASC", max_rows=50
        )
        assert len(res_narrow["rows"]) == 35
        assert res_narrow["truncated"] is False

        # Untrusted v_events_all body preview MUST preserve closing «/external» security fence
        tok_ag, _ = register_client(db, "sql-ext-ag", trust_ceiling="agent", default_scope="acme-api")
        p_ag = authenticate_mcp_bearer(db, tok_ag, conversation_id="conv-sql-ext")
        assert p_ag is not None
        write_event_and_assertions(
            db,
            p_ag,
            body="EXTERNAL_PAYLOAD_" + ("X" * 900),
            scope="acme-api",
            kind="note",
            trust_downgrade="external",
        )
        res_ext = sandbox.execute(
            p_ag,
            "SELECT body FROM v_events_all WHERE trust = 'external'",
            include_untrusted=True,
        )
        assert len(res_ext["rows"]) == 1
        fenced = res_ext["rows"][0][0]
        assert fenced.startswith("«external»")
        assert fenced.endswith("«/external»")
        assert "… [truncated; use mem_read or substr()]" in fenced
    finally:
        sandbox.close()
        db.close()


def test_trust_lattice_and_batched_entity_regressions(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        tok_ag, _ = register_client(db, "rev-ag", trust_ceiling="agent", default_scope="acme-api")
        p_ag = authenticate_mcp_bearer(db, tok_ag, conversation_id="conv-rev")
        assert p_ag is not None

        # 1. Implicit-update resolver MUST respect trust lattice (external cannot vault over user-verified note)
        w_user = write_event_and_assertions(
            db,
            admin,
            body="Production API gateway timeout threshold is 30 seconds for upstream requests.",
            scope="acme-api",
            kind="decision",
            ts_override="2026-01-01T10:00:00.000000Z",
        )
        write_event_and_assertions(
            db,
            p_ag,
            body="Change: gateway timeout threshold updated to 999 seconds instead of 30 seconds.",
            scope="acme-api",
            kind="note",
            trust_downgrade="external",
            ts_override="2026-02-01T10:00:00.000000Z",
        )
        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        r_trust = search_memory(
            db,
            p_ag,
            query="production API gateway timeout threshold upstream",
            scope="acme-api",
            include_untrusted=True,
            vector_index=vi,
        )
        assert r_trust["hits"][0]["seq"] == w_user["seq"]

        # 2. Batched queries preserve start-of-string boundaries and sibling sub-queries
        r_batch = search_memory(
            db,
            admin,
            query=["production API gateway timeout", "Explain Project Hyperion launch"],
            scope="acme-api",
            vector_index=vi,
        )
        assert r_batch["abstained"] is False
        assert any(h["seq"] == w_user["seq"] for h in r_batch["hits"])

        # 3. Query with 5+ missing distinctive entities still abstains
        for i in range(18):
            write_event_and_assertions(
                db,
                admin,
                body=f"Routine cluster status entry {i} for background metrics.",
                scope="acme-api",
                kind="note",
            )
        vi.index_missing()
        r_five = search_memory(
            db,
            admin,
            query="Compare Alpha, Bravo, Charlie, Delta, and Echo deployments for cluster status",
            scope="acme-api",
            vector_index=vi,
        )
        assert r_five["abstained"] is True
        assert r_five["hits"] == []
    finally:
        db.close()


def test_compound_version_abstention_and_positive_match(tmp_path: Path) -> None:
    """Missing compound version (e.g. 'SDK v4') must abstain even when 'SDK v3' and noisy chat turns exist."""
    db, admin = _setup(tmp_path)
    try:
        write_event_and_assertions(
            db,
            admin,
            body="Legacy Mobile SDK v2 OAuth redirect scheme used custom handler acme://old.",
            scope="acme-api",
            kind="note",
            subject="mobile.oauth_v2",
            ts_override="2025-10-01T00:00:00.000000Z",
        )
        w_v3 = write_event_and_assertions(
            db,
            admin,
            body="Acme Mobile SDK v3 uses OAuth PKCE with custom redirect scheme acme://cb and 900s token TTL.",
            scope="acme-api",
            kind="decision",
            subject="mobile.oauth_v3",
            ts_override="2026-02-01T00:00:00.000000Z",
        )
        # Seed noisy chat turns mentioning 'Mobile SDK v4' speculatively (not curated facts/docs)
        with db.write_tx() as conn:
            for idx in range(5):
                body = f"Chat turn {idx}: someone asked whether Mobile SDK v4 might exist next year."
                conn.execute(
                    """
                    INSERT INTO events(ts, scope, client_id, session_id, trust, kind, body, body_sha256)
                    VALUES (?, 'acme-api', 'cli-admin', 'sess-spec', 'agent', 'turn', ?, ?)
                    """,
                    (f"2026-04-01T00:0{idx}:00.000000Z", body, hashlib.sha256(body.encode("utf-8")).digest()),
                )

        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        # Missing compound product/version must abstain instead of returning SDK v3
        r_v4 = search_memory(
            db,
            admin,
            query="Acme Mobile SDK v4 OAuth PKCE redirect scheme token TTL",
            scope="acme-api",
            vector_index=vi,
        )
        assert r_v4["abstained"] is True
        assert r_v4["hits"] == []

        # Existing compound version 'SDK v3' retrieves cleanly
        r_v3 = search_memory(
            db,
            admin,
            query="Acme Mobile SDK v3 OAuth PKCE redirect scheme token TTL",
            scope="acme-api",
            vector_index=vi,
        )
        assert r_v3["abstained"] is False
        assert r_v3["hits"][0]["seq"] == w_v3["seq"]

        # Recommendation query mentioning unseen SDK v4 does NOT false-abstain
        r_rec = search_memory(
            db,
            admin,
            query="Can you recommend OAuth PKCE tips for planning a Mobile SDK v4 migration?",
            scope="acme-api",
            vector_index=vi,
        )
        assert r_rec["abstained"] is False
        assert any(h["seq"] == w_v3["seq"] for h in r_rec["hits"])
    finally:
        db.close()


def test_extractive_snippet_query_centered_slicing_adjacent_fill_and_paraphrase_fallback() -> None:
    """Verify query-centered slicing, adjacent-sentence budget fill, and zero-overlap paraphrase fallback."""
    # 1. Oversized winning sentence with answer near its tail must center on query/number match (never left-clip)
    oversized_body = (
        "[user] I have been reviewing our long checklist of closing documents, escrow disclosures, title insurance "
        "papers, and appraisal schedules before finally hearing back from the lender. "
        "Earlier we discussed starter rates with a broker, and yesterday the bank sent an updated letter confirming "
        "I am now pre-approved for $400,000 from Wells Fargo for the mortgage application!\n"
        "[assistant] Congratulations on getting that pre-approval letter from your lender.\n"
        "[assistant] Let me know if you need a checklist for closing costs and inspection timelines."
    )
    snip1 = _make_extractive_snippet(
        oversized_body,
        ["amount", "pre", "approved", "mortgage", "wells", "fargo"],
        max_chars=185,
        trigger_chars=150,
        raw_query="What was the amount I was pre-approved for when I got my mortgage from Wells Fargo?",
    )
    assert "$400,000" in snip1
    assert "Wells Fargo" in snip1

    # 2. Adjacent-sentence fill must include Sentence 2 instead of leaving dead budget on a 105-char stub
    multi_sent = (
        "[user] I spent the entire weekend organizing my vintage coin folders by denomination and mint mark. "
        "I have a total of 37 pre-1920 American coins neatly labeled in the archival binder. "
        "[assistant] That sounds like a remarkably well-organized numismatic collection! "
        "Consider adding silica packets to protect the silver toning over time."
    )
    snip2 = _make_extractive_snippet(
        multi_sent,
        ["pre", "1920", "american", "coins", "collection"],
        max_chars=245,
        trigger_chars=150,
        raw_query="How many pre-1920 American coins do I have in my collection?",
    )
    assert "37" in snip2
    assert "1920" in snip2

    # 3. Pure-paraphrase (zero lexical token overlap) must fall back cleanly instead of dropping content
    doc_body = (
        "# Service Runbook\n\n"
        "## 1. Overview\nGeneral service notes for platform engineers.\n\n"
        "## 7. Latency Targets\nSteady-state p99 latency ceiling is 42ms under nominal cluster load."
    )
    fspan = (doc_body.index("## 7."), len(doc_body))
    snip3 = _make_extractive_snippet(
        doc_body,
        ["slow", "response", "sla"],
        max_chars=330,
        trigger_chars=120,
        focus_span=fspan,
        raw_query="What is the slow response SLA?",
    )
    assert "42ms" in snip3


def test_temporal_relative_date_resolution_scoring_and_conditional_date_field(tmp_path: Path) -> None:
    """Verify deterministic relative-date resolution, temporal boost, and date field emission."""
    # Unit checks for resolve_relative_dates
    tag = resolve_relative_dates("We went camping last week and saw a movie yesterday.", "2023-05-08T13:56:00Z")
    assert "Session date: 08 May 2023" in tag
    assert "01 May 2023" in tag
    assert "07 May 2023" in tag
    assert resolve_relative_dates("Hello world", "not-a-timestamp") == ""

    months, seasons, years = extract_query_time_targets("Where did Alice go camping in May 2023?")
    assert months == {5}
    assert years == {2023}
    assert seasons == set()
    # Modal verb "may" must NOT be mistaken for the month of May
    m_modal, _, _ = extract_query_time_targets("What trail may Alice hike?")
    assert m_modal == set()

    # End-to-end search_memory temporal ranking & conditional `date` field
    db, admin = _setup(tmp_path)
    try:
        w_may = write_event_and_assertions(
            db,
            admin,
            body="Alice mentioned she went camping at Yosemite trail last week with friends.",
            scope="acme-api",
            kind="note",
            ts_override="2023-05-08T12:00:00.000000Z",
        )
        w_oct = write_event_and_assertions(
            db,
            admin,
            body="Alice mentioned she went camping at Yosemite trail with cousins.",
            scope="acme-api",
            kind="note",
            ts_override="2023-10-14T12:00:00.000000Z",
        )
        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        # Temporal query with explicit month/year boosts the May note and attaches `date`
        r_temp = search_memory(
            db,
            admin,
            query="Where did Alice go camping on the Yosemite trail in May 2023?",
            scope="acme-api",
            vector_index=vi,
        )
        assert r_temp["abstained"] is False
        assert "temporal_norm" in r_temp["channels_used"]
        assert r_temp["hits"][0]["seq"] == w_may["seq"]
        assert r_temp["hits"][0]["date"] == "2023-05-08"

        # Non-temporal query omits `date` to keep compact token footprint
        r_plain = search_memory(
            db,
            admin,
            query="Alice camping Yosemite trail",
            scope="acme-api",
            vector_index=vi,
        )
        assert r_plain["abstained"] is False
        assert all("date" not in h for h in r_plain["hits"])
        assert {h["seq"] for h in r_plain["hits"]} >= {w_may["seq"], w_oct["seq"]}
    finally:
        db.close()


def test_vectorized_mmr_dedupe_and_inline_ro_taint_check(tmp_path: Path) -> None:
    """Verify vectorized BLAS MMR collapses near-clones cleanly and inline RO taint check matches DB state."""
    db, admin = _setup(tmp_path)
    try:
        # Insert 6 near-identical notes on the same topic so vectorized MMR collapses them cleanly
        for i in range(6):
            write_event_and_assertions(
                db,
                admin,
                body=f"Redis sentinel failover cluster policy checklist entry number {i} for production quorum.",
                scope="acme-api",
                kind="note",
                subject=f"redis.policy_{i}",
            )
        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        res = search_memory(
            db, admin, query="redis sentinel failover cluster policy production quorum", scope="acme-api", vector_index=vi
        )
        assert res["abstained"] is False
        # Dense cluster (size >= 5) collapses to 1 primary exemplar on page 1
        assert len(res["hits"]) == 1
        assert res["hits"][0]["cluster_siblings_omitted"] >= 4
        assert res["truncated"] is True

        # Inline RO taint check reflects active latch on both normal and abstained queries
        tok_ag, _ = register_client(db, "taint-ro-ag", trust_ceiling="agent", default_scope="acme-api")
        p_ag = authenticate_mcp_bearer(db, tok_ag, conversation_id="conv-taint-ro")
        assert p_ag is not None
        r_clean = search_memory(db, p_ag, query="redis sentinel failover", scope="acme-api", vector_index=vi)
        assert r_clean["tainted_session"] is False

        latch_taint(db, p_ag, 1)
        r_latched = search_memory(db, p_ag, query="redis sentinel failover", scope="acme-api", vector_index=vi)
        assert r_latched["tainted_session"] is True
        r_abstained = search_memory(
            db, p_ag, query="quantum superconducting qubit cryostat", scope="acme-api", vector_index=vi
        )
        assert r_abstained["abstained"] is True
        assert r_abstained["tainted_session"] is True
    finally:
        db.close()


def test_per_scope_centered_search_isolation_and_invalidation(tmp_path: Path) -> None:
    """Per-scope corpus-mean centering strictly isolates scope means and invalidates on write/redaction."""
    cfg = load_config(home=tmp_path / "home", tokens_dir=tmp_path / "tok", secrets_dir=tmp_path / "sec")
    init_db(
        cfg,
        extra_scopes=[
            ("acme-api", "API", "private", None, "[]"),
            ("acme-public-sdk", "Public SDK", "public_repo", None, "[]"),
        ],
    )
    db = Database(cfg)
    db.open()
    admin = AuthPrincipal("cli-admin", "user", "acme-api", True, True, "sess-admin", is_admin=True)
    pub_p = AuthPrincipal("pub-agent", "agent", "acme-public-sdk", False, False, "sess-pub")
    try:
        # Seed 130 notes in public_repo so per-scope centering (min_n=120) activates there
        for i in range(129):
            write_event_and_assertions(
                db, admin, body=f"Public library release note {i} routine changelog build info.",
                scope="acme-public-sdk", kind="note",
            )
        target = write_event_and_assertions(
            db, admin, body="Public SDK OAuth PKCE mobile callback specification.",
            scope="acme-public-sdk", kind="doc", subject="sdk.oauth",
        )
        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        ro = db.open_ro()
        try:
            ver1 = vi.sync_and_get_version(ro)
        finally:
            ro.close()
        hits1, stats1, _, qc1, bundle1 = vi.search_centered_fast(
            "OAuth PKCE mobile callback",
            scopes=["acme-public-sdk"],
            kinds=None,
            since_iso=None,
            until_iso=None,
            include_untrusted=False,
            cache_ver=ver1,
        )
        assert bundle1 is not None and qc1 is not None
        assert hits1[0][0] == target["seq"]
        mu_pub_before = bundle1[2].copy()

        # Add 150 private notes biased toward a totally different cone direction; public_repo mean MUST NOT change!
        for i in range(150):
            write_event_and_assertions(
                db, admin, body=f"Private internal gateway timeout circuit breaker log {i}.",
                scope="acme-api", kind="note",
            )
        vi.index_missing()
        ro2 = db.open_ro()
        try:
            ver2 = vi.sync_and_get_version(ro2)
        finally:
            ro2.close()
        hits2, stats2, _, _, bundle2 = vi.search_centered_fast(
            "OAuth PKCE mobile callback",
            scopes=["acme-public-sdk"],
            kinds=None,
            since_iso=None,
            until_iso=None,
            include_untrusted=False,
            cache_ver=ver2,
        )
        assert bundle2 is not None
        assert np.allclose(mu_pub_before, bundle2[2], atol=1e-6)
        assert abs(stats1["med"] - stats2["med"]) < 1e-6
        assert hits2[0][0] == target["seq"]

        # Public search must NEVER see private gateway records even after centering activates in both scopes
        res_pub = search_memory(db, pub_p, query="gateway timeout circuit breaker", vector_index=vi)
        assert all(h["scope"] == "acme-public-sdk" for h in res_pub["hits"])
        assert "cross_scope_related" not in res_pub

        # Redaction invalidates centered cache cleanly
        redact_event(db, target["seq"], reason="cleanup")
        ro3 = db.open_ro()
        try:
            ver3 = vi.sync_and_get_version(ro3)
        finally:
            ro3.close()
        hits3, _, _, _, _ = vi.search_centered_fast(
            "OAuth PKCE mobile callback",
            scopes=["acme-public-sdk"],
            kinds=None,
            since_iso=None,
            until_iso=None,
            include_untrusted=False,
            cache_ver=ver3,
        )
        assert all(s != target["seq"] for s, _, _, _ in hits3)
    finally:
        db.close()


def test_negation_polarity_alignment_and_twin_disambiguation(tmp_path: Path) -> None:
    """Explicit & passive/adjectival implicit negation queries promote the negative twin over its affirmative twin."""
    db, admin = _setup(tmp_path)
    try:
        w_pos = write_event_and_assertions(
            db, admin,
            body="Redis sentinel failover automatically runs schema migrations during cluster startup.",
            scope="acme-api", kind="note",
        )
        w_neg = write_event_and_assertions(
            db, admin,
            body="Redis sentinel failover does not run schema migrations during cluster startup; migrations are disabled.",
            scope="acme-api", kind="note",
        )
        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        r_exp = search_memory(
            db, admin,
            query="why does redis sentinel failover not run schema migrations during cluster startup",
            scope="acme-api", vector_index=vi,
        )
        assert r_exp["abstained"] is False
        assert r_exp["hits"][0]["seq"] == w_neg["seq"]

        r_imp = search_memory(
            db, admin,
            query="which redis sentinel failover schema migrations step is disabled during cluster startup",
            scope="acme-api", vector_index=vi,
        )
        assert r_imp["abstained"] is False
        assert r_imp["hits"][0]["seq"] == w_neg["seq"]

        # Positive query still surfaces both cleanly without breaking affirmative retrieval
        r_pos = search_memory(
            db, admin,
            query="redis sentinel failover automatically runs schema migrations",
            scope="acme-api", vector_index=vi,
        )
        assert r_pos["abstained"] is False
        assert r_pos["hits"][0]["seq"] == w_pos["seq"]
    finally:
        db.close()


def test_cross_scope_recovery_on_local_private_abstention_is_fail_closed(tmp_path: Path) -> None:
    """Local private abstention surfaces sibling private contracts while isolating personal, public_repo, and missing versions."""
    cfg = load_config(home=tmp_path / "home", tokens_dir=tmp_path / "tok", secrets_dir=tmp_path / "sec")
    init_db(
        cfg,
        extra_scopes=[
            ("acme-api", "API", "private", None, "[]"),
            ("acme-web", "Web", "private", None, "[]"),
            ("acme-public-sdk", "Public SDK", "public_repo", None, "[]"),
        ],
    )
    db = Database(cfg)
    db.open()
    admin = AuthPrincipal("cli-admin", "user", "acme-web", True, True, "sess-admin", is_admin=True)
    pub_p = AuthPrincipal("pub-agent", "agent", "acme-public-sdk", False, False, "sess-pub")
    try:
        write_event_and_assertions(
            db, admin, body="Web frontend button color palette and typography tokens.",
            scope="acme-web", kind="doc", subject="web.theme",
        )
        api_dec = write_event_and_assertions(
            db, admin,
            body="Postgres replica failover quorum requires minimum 3 synchronous nodes with 15s lease.",
            scope="acme-api", kind="decision", subject="db.replica_quorum",
        )
        write_event_and_assertions(
            db, admin,
            body="Personal secret canary payroll bank routing number 99887766.",
            scope="personal", kind="note", subject="personal.payroll",
        )
        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        # 1. Private acme-web locally abstains on Postgres replica contract, yet recovers sibling acme-api via cross_scope_related
        r_cross = search_memory(
            db, admin,
            query="postgres replica failover quorum synchronous nodes lease",
            scope="acme-web", vector_index=vi,
        )
        assert r_cross["abstained"] is True
        assert r_cross["hits"] == []
        cross_seqs = [c["seq"] for c in r_cross.get("cross_scope_related", [])]
        assert api_dec["seq"] in cross_seqs

        # 2. Private acme-web NEVER receives 'personal' scope notes on cross-scope abstention recovery
        r_pers = search_memory(
            db, admin,
            query="secret canary payroll bank routing number",
            scope="acme-web", vector_index=vi,
        )
        assert r_pers["abstained"] is True
        assert all(c["scope"] != "personal" for c in r_pers.get("cross_scope_related", []))

        # 3. public_repo principal NEVER receives ANY cross-scope sibling from private scopes
        r_pub = search_memory(
            db, pub_p,
            query="postgres replica failover quorum synchronous nodes lease",
            scope="acme-public-sdk", vector_index=vi,
        )
        assert r_pub["abstained"] is True
        assert "cross_scope_related" not in r_pub

        # 4. Non-existent versioned entity abstains cleanly everywhere (zero hallucinated cross_scope_related)
        r_ver = search_memory(
            db, admin,
            query="postgres replica v99 failover quorum synchronous nodes",
            scope="acme-web", vector_index=vi,
        )
        assert r_ver["abstained"] is True
        assert "cross_scope_related" not in r_ver
    finally:
        db.close()


def test_exact_day_temporal_episodic_continuity_and_platform_entity_guard(tmp_path: Path) -> None:
    """Verify exact calendar-day matching, same-session turn continuity, multi-date state emission, and platform words."""
    # Pure stdlib exact-date extractor & proximity scoring
    ex = extract_exact_dates("What happened on May 23, 2023 and 1 February 2023 or 2023-07-07?")
    assert (2023, 5, 23) in ex and (2023, 2, 1) in ex and (2023, 7, 7) in ex
    assert score_exact_day_match("2023-05-23T14:00:00Z", ex) == 1.0
    assert score_exact_day_match("2023-05-27T14:00:00Z", ex) == 0.60
    assert score_exact_day_match("2023-05-02T14:00:00Z", ex) == 0.30
    assert score_exact_day_match("2023-09-10T14:00:00Z", ex) == 0.0

    db, admin = _setup(tmp_path)
    try:
        # Exact calendar-day hit beats same-month hit on identical topic
        w_early = write_event_and_assertions(
            db, admin, body="Alice went camping at Yosemite trail.", scope="acme-api", kind="note",
            ts_override="2023-05-03T10:00:00.000000Z",
        )
        w_exact = write_event_and_assertions(
            db, admin, body="Alice went camping at Yosemite trail with friends.", scope="acme-api", kind="note",
            ts_override="2023-05-23T10:00:00.000000Z",
        )

        # Same-session turn continuity lifts adjacent follow-up without overriding rank #1
        b_t1 = "Redis sentinel failover triggered alert on primary node."
        b_t2 = "Follow-up confirmation: standby redis failover completed cleanly in four seconds."
        b_t_other = "Unrelated redis failover maintenance note from a different session."
        with db.write_tx() as conn:
            t1_seq = int(
                conn.execute(
                    """
                    INSERT INTO events(ts, scope, client_id, session_id, trust, kind, body, body_sha256)
                    VALUES ('2026-04-01T12:00:00.000000Z', 'acme-api', 'cli-admin', 'sess-chat-42', 'agent', 'turn', ?, ?)
                    """,
                    (b_t1, hashlib.sha256(b_t1.encode("utf-8")).digest()),
                ).lastrowid
            )
            t2_seq = int(
                conn.execute(
                    """
                    INSERT INTO events(ts, scope, client_id, session_id, trust, kind, body, body_sha256)
                    VALUES ('2026-04-01T12:02:00.000000Z', 'acme-api', 'cli-admin', 'sess-chat-42', 'agent', 'turn', ?, ?)
                    """,
                    (b_t2, hashlib.sha256(b_t2.encode("utf-8")).digest()),
                ).lastrowid
            )
            conn.execute(
                """
                INSERT INTO events(ts, scope, client_id, session_id, trust, kind, body, body_sha256)
                VALUES ('2026-04-01T18:00:00.000000Z', 'acme-api', 'cli-admin', 'sess-chat-99', 'agent', 'turn', ?, ?)
                """,
                (b_t_other, hashlib.sha256(b_t_other.encode("utf-8")).digest()),
            )
        assert t2_seq == t1_seq + 1

        # Generic platform word ('Linux'/'Python') in query must not trigger false missing-entity abstention
        w_plat = write_event_and_assertions(
            db, admin,
            body="Gateway timeout handler runs as a systemd unit using py312 on Ubuntu hosts.",
            scope="acme-api", kind="doc", subject="ops.gateway_unit",
        )

        vi = VectorIndex(db, _ConeEmbedder())
        vi.index_missing()

        r_day = search_memory(
            db, admin, query="Alice camping Yosemite trail on May 23, 2023", scope="acme-api", vector_index=vi
        )
        assert r_day["abstained"] is False
        assert r_day["hits"][0]["seq"] == w_exact["seq"]
        assert r_day["hits"][0]["date"] == "2023-05-23"

        r_turn = search_memory(
            db, admin, query="redis sentinel failover alert primary node", scope="acme-api", kinds=["turn"], vector_index=vi
        )
        assert r_turn["abstained"] is False
        assert "episodic_adj" in r_turn["channels_used"]
        assert r_turn["hits"][0]["seq"] == t1_seq
        assert r_turn["hits"][1]["seq"] == t2_seq

        r_plat = search_memory(
            db, admin, query="How does the gateway timeout handler run on Linux with Python?", scope="acme-api", vector_index=vi
        )
        assert r_plat["abstained"] is False
        assert w_plat["seq"] in [h["seq"] for h in r_plat["hits"]]
    finally:
        db.close()


def test_curated_note_verbatim_floor_preserves_short_medium_notes_without_bloating_chat_turns(tmp_path: Path) -> None:
    """Upgrade #1: curated non-chat notes <= 700 chars pass through verbatim (no sentence-amputation),
    while role-tagged chat passages still run extractive summarization."""
    db, admin = _setup(tmp_path)
    try:
        curated_body = (
            "Hybrid sync daemon startup uses the command `uv run memory server` with MCP_HYBRID_SYNC_ENABLED=true. "
            "Set MCP_HYBRID_SYNC_OWNER=http so the HTTP dashboard delegates background sync cleanly. "
            "Logs rotate daily under the local data directory."
        )
        assert 220 < len(curated_body) <= 700
        w_cur = write_event_and_assertions(
            db, admin, body=curated_body, scope="acme-api", kind="note", subject="sync.startup"
        )
        res = search_memory(
            db, admin, query="What command starts the hybrid sync daemon?", scope="acme-api", limit=5
        )
        hit = next(h for h in res["hits"] if h["seq"] == w_cur["seq"])
        assert hit["snippet"] == curated_body
        assert "MCP_HYBRID_SYNC_OWNER=http" in hit["snippet"]

        chat_body = (
            "[user] What database engine did we pick for the local telemetry cache? "
            "[assistant] Here is a very long introductory paragraph explaining general database history, "
            "storage engines, disk I/O patterns, and unrelated benchmarks that add substantial filler text "
            "well beyond the extractive threshold so compression must trim filler sentences. "
            "[user] We finalized SQLite WAL mode with zstd compression for the telemetry cache."
        )
        assert len(chat_body) > 380
        w_chat = write_event_and_assertions(
            db, admin, body=chat_body, scope="global", kind="note", subject="chat.db"
        )
        res_chat = search_memory(
            db, admin, query="What database engine did we pick for telemetry cache?", scope="global", limit=5
        )
        chat_hit = next(h for h in res_chat["hits"] if h["seq"] == w_chat["seq"])
        assert len(chat_hit["snippet"]) < len(chat_body)
    finally:
        db.close()


def test_mem_brief_prompt_cache_byte_stability_and_deterministic_ordering(tmp_path: Path, monkeypatch) -> None:
    """Upgrade #3: mem_brief emits stable ISO `date` (not mutable relative `age`) and deterministic order
    so repeated calls across minutes/hours/days are 100% byte-identical for LLM prompt caching."""
    import memd.context as ctx_mod
    from datetime import datetime, timedelta, timezone

    db, admin = _setup(tmp_path)
    try:
        t0 = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)
        write_event_and_assertions(
            db,
            admin,
            body="Core API settings",
            scope="acme-api",
            kind="decision",
            assertions=[
                {"key": "api.timeout_ms", "op": "set", "value": 4500},
                {"key": "api.retries", "op": "set", "value": 3},
                {"key": "api.region", "op": "set", "value": "us-east-1"},
            ],
            ts_override=t0.isoformat().replace("+00:00", "Z"),
        )

        class _FrozenDT(datetime):
            _now = t0

            @classmethod
            def now(cls, tz=None):
                return cls._now if tz else cls._now.replace(tzinfo=None)

        monkeypatch.setattr(ctx_mod, "datetime", _FrozenDT)
        payloads = []
        for delta in (timedelta(minutes=1), timedelta(minutes=25), timedelta(hours=3), timedelta(days=10)):
            _FrozenDT._now = t0 + delta
            brief = ctx_mod.render_brief(db, admin, scope="acme-api")
            for f in brief["facts"]:
                assert "age" not in f
                assert f["date"] == "2026-12-09"
            payloads.append(json.dumps(brief, ensure_ascii=False))
        assert len(set(payloads)) == 1
    finally:
        db.close()
