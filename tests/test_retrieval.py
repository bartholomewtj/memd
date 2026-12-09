"""Core retrieval tests: FTS5 fuzzing, <3-char tokens, trigram/GLOB grep, revision shadowing, recency scale, abstention, stat(), vectors."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

from memd.auth import AuthPrincipal
from memd.config import load_config
from memd.context import render_brief
from memd.db import Database, init_db
from memd.search import read_event_window, search_memory
from memd.state import write_event_and_assertions
from memd.vectors import VectorIndex, l2_normalize


def _setup(tmp_path: Path) -> tuple[Database, AuthPrincipal]:
    cfg = load_config(home=tmp_path / "home", tokens_dir=tmp_path / "tok", secrets_dir=tmp_path / "sec")
    init_db(
        cfg,
        extra_scopes=[
            ("acme-api", "API", "private", None, "[]"),
            ("acme-billing", "Billing", "private", None, "[]"),
        ],
    )
    db = Database(cfg)
    db.open()
    admin = AuthPrincipal("cli-admin", "user", "acme-api", True, True, None, is_admin=True)
    return db, admin


def test_fts5_fuzzing_and_short_tokens(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        write_event_and_assertions(
            db, admin, body="Cloudflare D1 database uses CI pipeline and UI tests", scope="acme-api"
        )
        # Weird FTS5 operators & unbalanced punctuation must never crash (L1)
        for q in [
            "NOT OR AND NEAR",
            'foo (bar "unclosed',
            "D1 CI UI",
            "*** ??? ::: ---",
            "a:b c^d +e -f",
        ]:
            res = search_memory(db, admin, query=q, scope="acme-api")
            assert "hits" in res

        # <3-char tokens hit via Porter FTS5 cleanly
        res_short = search_memory(db, admin, query="D1 CI", scope="acme-api")
        assert res_short["abstained"] is False
        assert len(res_short["hits"]) == 1
        assert "porter_fts" in res_short["channels_used"]
    finally:
        db.close()


def test_trigram_and_sqlite_literal_glob_grep(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        write_event_and_assertions(
            db,
            admin,
            body="Migrated src/billing/calc_revenue_v3.py to read net_amount_v3 column",
            scope="acme-billing",
        )
        res_id = search_memory(db, admin, query="net_amount_v3", scope="acme-billing")
        assert res_id["abstained"] is False
        assert len(res_id["hits"]) == 1

        res_glob = search_memory(db, admin, query="*calc_revenue_v?*", scope="acme-billing", mode="grep")
        assert res_glob["abstained"] is False
        assert len(res_glob["hits"]) == 1
        assert "grep" in res_glob["channels_used"]
    finally:
        db.close()


def test_revision_shadowing_and_mem_read_scope_bounds(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        r1 = write_event_and_assertions(
            db, admin, body="Invoice settlement cutoff is 17:00 UTC (v1)", scope="acme-billing", kind="decision"
        )
        # Interleave an event in another scope to test mem_read scope bounds (L3)
        other = write_event_and_assertions(
            db, admin, body="Unrelated acme-api event", scope="acme-api", kind="note"
        )
        r2 = write_event_and_assertions(
            db,
            admin,
            body="Invoice settlement cutoff moved to 21:00 UTC (v2)",
            scope="acme-billing",
            kind="decision",
            supersedes_seq=r1["seq"],
        )

        # Query matching v1 phrasing ("17:00") promotes v2 and shadows v1
        res = search_memory(db, admin, query="settlement cutoff 17:00", scope="acme-billing")
        assert res["abstained"] is False
        assert res["hits"][0]["seq"] == r2["seq"]
        assert any(s["old_seq"] == r1["seq"] and s["latest_seq"] == r2["seq"] for s in res["shadowed_superseded"])

        # include_superseded=True returns v1 too
        res_sup = search_memory(
            db, admin, query="settlement cutoff 17:00", scope="acme-billing", include_superseded=True
        )
        assert any(h["seq"] == r1["seq"] for h in res_sup["hits"])

        # mem_read bounded strictly to same scope (must NOT return `other` from acme-api!)
        win = read_event_window(db, admin, ref=f"mem://{r2['seq']}", before=5, after=5, include_history=True)
        seqs = [e["seq"] for e in win["events"]]
        assert other["seq"] not in seqs
        assert [c["seq"] for c in win["revision_chain"]] == [r1["seq"], r2["seq"]]
    finally:
        db.close()


def test_abstention_source_changed_and_recency_scale(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        # 1. File freshness check via os.stat()
        f = tmp_path / "deploy.yaml"
        f.write_text("region: ap-southeast-2\n", encoding="utf-8")
        mtime_ms = int(os.stat(f).st_mtime * 1000)

        w = write_event_and_assertions(
            db,
            admin,
            body="Deploy region configured in deploy.yaml for syd",
            scope="acme-api",
            source_uri=str(f),
        )
        with db.write_tx() as conn:
            conn.execute("UPDATE meta SET v = '1' WHERE k = 'purge_mode'")
            conn.execute("UPDATE events SET source_mtime_ms = ? WHERE seq = ?", (mtime_ms, w["seq"]))
            conn.execute("UPDATE meta SET v = '0' WHERE k = 'purge_mode'")

        s1 = search_memory(db, admin, query="deploy.yaml syd", scope="acme-api")
        assert s1["hits"][0]["source_changed"] is False

        # Modify file mtime forward
        os.utime(f, (time.time() + 5, time.time() + 5))
        s2 = search_memory(db, admin, query="deploy.yaml syd", scope="acme-api")
        assert s2["hits"][0]["source_changed"] is True

        # 2. Abstention on nonsense query (L2)
        abs_res = search_memory(db, admin, query="zxqjv9981 blargfloop", scope="acme-api")
        assert abs_res["abstained"] is True
        assert abs_res["hits"] == []

        # 3. Scaled recency: strong older match still beats weak newer match (M8)
        w_old = write_event_and_assertions(
            db,
            admin,
            body="Exact kubernetes pod disruption budget and ingress controller configuration guide",
            scope="acme-api",
            ts_override="2025-01-01T00:00:00.000000Z",
        )
        write_event_and_assertions(
            db,
            admin,
            body="Quick mention of kubernetes",
            scope="acme-api",
            ts_override="2026-12-01T00:00:00.000000Z",
        )
        s_rank = search_memory(db, admin, query="kubernetes pod disruption budget ingress", scope="acme-api")
        assert s_rank["hits"][0]["seq"] == w_old["seq"]
    finally:
        db.close()


class _ToyConceptEmbedder:
    """Deterministic local embedder for unit-testing int8 pre-filtered cosine without network."""

    model_id = "toy-concept-v1"
    dim = 8

    def _vec(self, text: str) -> np.ndarray:
        t = text.lower()
        v = np.zeros(self.dim, dtype=np.float32)
        if any(w in t for w in ("throttle", "token-bucket", "jitter", "429", "bursty", "retry")):
            v[0] = 1.0
        if any(w in t for w in ("idempotency", "duplicate", "double-charge", "ledger")):
            v[1] = 1.0
        if any(w in t for w in ("canary", "private", "secret")):
            v[2] = 1.0
        if np.linalg.norm(v) == 0:
            v[7] = 1.0
        return l2_normalize(v)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(x) for x in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def test_arm3a_int8_vector_prefiltered_paraphrase_recall(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        w = write_event_and_assertions(
            db,
            admin,
            body="Apply token-bucket throttling with decorrelated jitter for upstream calls",
            scope="acme-api",
            kind="decision",
        )
        # Zero keyword overlap query!
        q = "Fix bursty 429 retries"

        # Lexical-only abstains
        lex = search_memory(db, admin, query=q, scope="acme-api")
        assert lex["abstained"] is True

        # With VectorIndex, pre-filtered int8 cosine retrieves it cleanly!
        vi = VectorIndex(db, _ToyConceptEmbedder())
        indexed = vi.index_missing()
        assert indexed == 1

        hyb = search_memory(db, admin, query=q, scope="acme-api", vector_index=vi)
        assert hyb["abstained"] is False
        assert "int8_vec" in hyb["channels_used"]
        assert hyb["hits"][0]["seq"] == w["seq"]
    finally:
        db.close()


def test_v22_long_doc_chunk_snippet_vector_revision_promotion_and_cross_scope(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        # 1. Long 4 KB doc with concept ONLY in Section 7 past char 3,000
        filler = ("Routine capacity review paragraph discussing historical baseline metrics. " * 45) + "\n\n"
        long_body = (
            "# ADR-099: Gateway Reliability\n\n"
            f"## 1. Background\n{filler}"
            f"## 2. Historical Notes\n{filler}"
            "## 7. Binding Production Policy\nApply token-bucket throttling with decorrelated jitter at 42ms.\n"
        )
        assert len(long_body) > 3000
        doc_w = write_event_and_assertions(
            db, admin, body=long_body, scope="acme-api", kind="doc", subject="adr.099_gateway"
        )

        # 2. Rich v1 superseded by terse CAB amendment (zero conceptual keywords in latest!)
        v1 = write_event_and_assertions(
            db, admin,
            body="Ledger idempotency duplicate-charge guard v1: hold keys 24h.",
            scope="acme-billing", kind="decision", subject="ledger.dedupe",
        )
        v2 = write_event_and_assertions(
            db, admin,
            body="CAB-900 final: 72h window.",
            scope="acme-billing", kind="decision", subject="ledger.cab_900",
            supersedes_seq=v1["seq"],
        )

        # 3. Sibling-scope private addendum in acme-billing referencing the same throttling concept
        sib = write_event_and_assertions(
            db, admin,
            body="Ops addendum: token-bucket jitter burst ceiling raised to 99ms.",
            scope="acme-billing", kind="note", subject="ops.jitter_addendum",
            assertions=[
                {"key": "ops.jitter_ceiling_ms", "op": "set", "value": 99},
                {"key": "ops.jitter_owner", "op": "set", "value": "sre-apac"},
            ],
        )

        vi = VectorIndex(db, _ToyConceptEmbedder())
        vi.index_missing()

        # Verify long-doc chunk retrieval centers snippet on Section 7 AND surfaces cross_scope_related + sibling facts!
        r_doc = search_memory(db, admin, query="Fix bursty 429 retries", scope="acme-api", vector_index=vi)
        assert r_doc["hits"][0]["seq"] == doc_w["seq"]
        assert "42ms" in r_doc["hits"][0]["snippet"]
        assert "# ADR-099: Gateway Reliability" in r_doc["hits"][0]["snippet"]
        assert any(x["seq"] == sib["seq"] and x["scope"] == "acme-billing" for x in r_doc.get("cross_scope_related", []))
        assert any(x["key"] == "ops.jitter_ceiling_ms" for x in r_doc.get("cross_scope_state", []))
        assert any(x["key"] == "ops.jitter_owner" for x in r_doc.get("cross_scope_state", []))

        # Verify vector revision-chain promotion bridges conceptual query -> v1 -> terse CAB-900 + supersedes_context!
        r_rev = search_memory(db, admin, query="stop double-charge duplicates", scope="acme-billing", vector_index=vi)
        assert r_rev["hits"][0]["seq"] == v2["seq"]
        assert "72h window" in r_rev["hits"][0]["snippet"]
        assert "idempotency" in r_rev["hits"][0].get("supersedes_context", "").lower()
    finally:
        db.close()


def test_v23_scope_unique_brief_precise_newer_seqs_bulk_folding_and_lean_mem_read(tmp_path: Path) -> None:
    db, admin = _setup(tmp_path)
    try:
        # 1. Scope-unique L0 facts must rank ahead of multi-scope standardized baseline clones in mem_brief
        write_event_and_assertions(
            db, admin, body="Core failover RPO/RTO targets", scope="acme-api", kind="decision",
            assertions=[
                {"key": "bcp.rpo_min", "op": "set", "value": 12},
                {"key": "bcp.rto_min", "op": "set", "value": 25},
            ],
        )
        # Write 12 standardized baselines identically in BOTH scopes later in time
        for i in range(12):
            for sc in ("acme-api", "acme-billing"):
                write_event_and_assertions(
                    db, admin, body=f"Standardized baseline flag_{i} = true", scope=sc, kind="note",
                    assertions=[{"key": f"baseline.flag_{i}", "op": "set", "value": True}],
                )
        # Write an unrelated newer note containing generic token 'min' (must NOT false-alarm bcp.rpo_min!)
        write_event_and_assertions(
            db, admin, body="CI build timeout is 18 min on ubuntu-24.04", scope="acme-api", kind="note", subject="ci.note"
        )

        brief = render_brief(db, admin, scope="acme-api")
        keys_in_brief = [f["key"] for f in brief["facts"]]
        assert "bcp.rpo_min" in keys_in_brief[:4]
        assert "bcp.rto_min" in keys_in_brief[:4]
        rpo_entry = next(f for f in brief["facts"] if f["key"] == "bcp.rpo_min")
        assert "newer_related_seqs" not in rpo_entry

        # Genuine newer note referencing both 'bcp' and 'rpo' DOES trigger newer_related_seqs
        p_s2 = AuthPrincipal("cli-admin", "user", "acme-api", True, True, "sess-bcp-review", is_admin=True)
        upd = write_event_and_assertions(
            db, p_s2, body="BCP review: propose tightening RPO from 12 to 8 minutes", scope="acme-api", kind="note", subject="bcp.review"
        )
        brief2 = render_brief(db, admin, scope="acme-api")
        rpo_entry2 = next(f for f in brief2["facts"] if f["key"] == "bcp.rpo_min")
        assert upd["seq"] in rpo_entry2.get("newer_related_seqs", [])

        # 2. Bulk repetitive template cluster (12 clones) folds out behind bespoke curated decision on Page 1
        p_s3 = AuthPrincipal("cli-admin", "user", "acme-api", True, True, "sess-dba", is_admin=True)
        bespoke = write_event_and_assertions(
            db, p_s3, body="Production PgBouncer connection pooling policy: 28 slots, 3800ms wait, 240s idle recycle.",
            scope="acme-api", kind="decision", subject="api.dba_policy",
        )
        for j in range(12):
            p_reg = AuthPrincipal("cli-admin", "user", "acme-api", True, True, f"sess-reg-{j}", is_admin=True)
            write_event_and_assertions(
                db, p_reg,
                body=f"Regional PgBouncer connection pooling template (region-{j}): {16 + j} slots, 1500ms wait.",
                scope="acme-api", kind="decision", subject=f"reg.pg_pool_{100 + j}",
            )
        srch = search_memory(db, admin, query="PgBouncer connection pooling slots wait", scope="acme-api")
        assert srch["hits"][0]["seq"] == bespoke["seq"]
        assert all(not str(h.get("subject", "")).startswith("reg.pg_pool_") for h in srch["hits"])

        # 3. Smart lean mem_read defaults to target event only for curated kinds AND attaches superseded_by_seq
        p_s4 = AuthPrincipal("cli-admin", "user", "acme-api", True, True, "sess-dba-sup", is_admin=True)
        sup = write_event_and_assertions(
            db, p_s4, body="DBA-999 final: 30 slots, 3500ms wait.",
            scope="acme-api", kind="decision", subject="api.dba_999", supersedes_seq=bespoke["seq"],
        )
        r_new = read_event_window(db, admin, ref=f"mem://{sup['seq']}")
        assert len(r_new["events"]) == 1
        assert r_new["events"][0]["seq"] == sup["seq"]
        assert "superseded_by_seq" not in r_new["events"][0]

        r_old = read_event_window(db, admin, ref=f"mem://{bespoke['seq']}")
        assert len(r_old["events"]) == 1
        assert r_old["events"][0]["superseded_by_seq"] == sup["seq"]

        # 4. Multi-query mem_search preserves per-subquery coverage (zero cross-query dilution)
        r_multi = search_memory(
            db, admin,
            query=["PgBouncer connection pooling 30 slots", "BCP tightening RPO"],
            scope="acme-api",
        )
        hit_seqs = {h["seq"] for h in r_multi["hits"]}
        assert sup["seq"] in hit_seqs and upd["seq"] in hit_seqs
    finally:
        db.close()
