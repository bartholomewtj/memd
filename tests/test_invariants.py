"""Storage invariant tests: fold == rebuild (Hypothesis), append-only triggers, GLOB checks, CAS rollback, supersession heads."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from memd.auth import AuthPrincipal
from memd.config import load_config
from memd.db import Database, init_db
from memd.state import (
    MemdError,
    pin_fact,
    rebuild_derived,
    redact_event,
    resolve_proposal,
    write_event_and_assertions,
)


def _make_db(tmp_path: Path) -> Database:
    cfg = load_config(home=tmp_path / "home", tokens_dir=tmp_path / "tok", secrets_dir=tmp_path / "sec")
    init_db(cfg, extra_scopes=[("acme-api", "API scope", "private", None, '["api"]')])
    db = Database(cfg)
    db.open()
    return db


def _admin() -> AuthPrincipal:
    return AuthPrincipal("cli-admin", "user", "acme-api", True, True, None, is_admin=True)


def _agent(conv: str = "c1") -> AuthPrincipal:
    return AuthPrincipal("test-agent", "agent", "acme-api", True, True, conv, is_admin=False)


def _snapshot_derived(db: Database) -> dict[str, list[tuple]]:
    ro = db.open_ro()
    try:
        return {
            "facts": [tuple(r) for r in ro.execute("SELECT * FROM facts ORDER BY scope, key").fetchall()],
            "fact_history": [
                tuple(r) for r in ro.execute("SELECT * FROM fact_history ORDER BY assert_seq, scope, key").fetchall()
            ],
            "fact_proposals": [
                tuple(r) for r in ro.execute("SELECT * FROM fact_proposals ORDER BY assert_seq").fetchall()
            ],
            "event_supersessions": [
                tuple(r) for r in ro.execute("SELECT * FROM event_supersessions ORDER BY old_seq").fetchall()
            ],
        }
    finally:
        ro.close()


def _seed_agent_client(db: Database, cid: str = "test-agent") -> None:
    with db.write_tx() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO clients(id, token_hash, trust_ceiling, default_scope, can_write, can_assert, created_at) "
            "VALUES (?, NULL, 'agent', 'acme-api', 1, 1, '2026-01-01T00:00:00Z')",
            (cid,),
        )


@settings(max_examples=25, deadline=None)
@given(
    ops=st.lists(
        st.one_of(
            st.tuples(
                st.just("assert"),
                st.sampled_from(["user", "agent"]),
                st.sampled_from(["k.alpha", "k.beta", "k.list"]),
                st.sampled_from(["set", "unset", "add_item", "remove_item"]),
                st.sampled_from(["v1", "v2", "v3"]),
            ),
            st.tuples(st.just("pin"), st.sampled_from(["k.alpha", "k.beta"]), st.booleans()),
            st.tuples(st.just("resolve"), st.sampled_from(["approved", "rejected"])),
            st.tuples(st.just("supersede"), st.sampled_from(["user", "agent"])),
            st.tuples(st.just("redact_last")),
        ),
        min_size=3,
        max_size=18,
    )
)
def test_fold_equals_rebuild_property(tmp_path_factory: pytest.TempPathFactory, ops: list[tuple]) -> None:
    tmp_path = tmp_path_factory.mktemp("hyp")
    db = _make_db(tmp_path)
    _seed_agent_client(db)
    admin = _admin()
    agent = _agent()
    note_head: int | None = None
    all_seqs: list[int] = []

    try:
        for idx, op in enumerate(ops):
            ts = f"2026-06-01T00:00:{idx:02d}.000000Z"
            tag = op[0]
            if tag == "assert":
                _, actor, key, aop, val = op
                p = admin if actor == "user" else agent
                v = [val] if (key == "k.list" and aop == "set") else val
                if key != "k.list" and aop in ("add_item", "remove_item"):
                    aop = "set"
                try:
                    res = write_event_and_assertions(
                        db,
                        p,
                        body=f"op {idx} {key} {aop} {v}",
                        scope="acme-api",
                        assertions=[{"key": key, "op": aop, "value": v}],
                        ts_override=ts,
                    )
                    if "seq" in res:
                        all_seqs.append(res["seq"])
                except MemdError:
                    pass
            elif tag == "pin":
                _, key, pinned = op
                try:
                    pin_fact(db, "acme-api", key, pinned, ts_override=ts)
                except MemdError:
                    pass
            elif tag == "resolve":
                _, verdict = op
                ro = db.open_ro()
                prow = ro.execute("SELECT assert_seq FROM fact_proposals WHERE status = 'pending' ORDER BY assert_seq ASC LIMIT 1").fetchone()
                ro.close()
                if prow is not None:
                    resolve_proposal(db, int(prow["assert_seq"]), verdict, ts_override=ts)
            elif tag == "supersede":
                _, actor = op
                p = admin if actor == "user" else agent
                try:
                    res = write_event_and_assertions(
                        db,
                        p,
                        body=f"rev {idx}",
                        scope="acme-api",
                        kind="decision",
                        supersedes_seq=note_head,
                        ts_override=ts,
                    )
                    note_head = res["seq"]
                    all_seqs.append(note_head)
                except MemdError:
                    pass
            elif tag == "redact_last" and all_seqs:
                target = all_seqs.pop()
                try:
                    redact_event(db, target, "property-test")
                    if target == note_head:
                        note_head = None
                except MemdError:
                    pass

        before = _snapshot_derived(db)
        with db.write_tx() as conn:
            rebuild_derived(conn)
        after = _snapshot_derived(db)
        assert before == after
    finally:
        db.close()


def test_append_only_triggers_and_missing_meta_and_replace(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        res = write_event_and_assertions(db, _admin(), body="immutable fact", scope="acme-api")
        seq = res["seq"]

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            with db.write_tx() as conn:
                conn.execute("UPDATE events SET body = 'tampered' WHERE seq = ?", (seq,))

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            with db.write_tx() as conn:
                conn.execute("DELETE FROM events WHERE seq = ?", (seq,))

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            with db.write_tx() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO events(seq, ts, scope, client_id, session_id, trust, kind, body, body_sha256) "
                    "VALUES (?, '2026-01-01T00:00:00Z', 'acme-api', 'cli-admin', 's', 'user', 'note', 'replaced', X'00')",
                    (seq,),
                )

        # Even if purge_mode row is deleted from meta, triggers still ABORT (M3)
        with db.write_tx() as conn:
            conn.execute("DELETE FROM meta WHERE k = 'purge_mode'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            with db.write_tx() as conn:
                conn.execute("UPDATE events SET body = 'still-blocked' WHERE seq = ?", (seq,))
    finally:
        db.close()


def test_glob_charset_checks(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        for bad_scope in ["A", "UPPER", "has space", "bad/slash", "x" * 37]:
            with pytest.raises(sqlite3.IntegrityError):
                with db.write_tx() as conn:
                    conn.execute(
                        "INSERT INTO scopes(scope, description, visibility, created_at) VALUES (?, 'd', 'private', '2026-01-01T00:00:00Z')",
                        (bad_scope,),
                    )

        for bad_client in ["x", "BadCase", "a b", "semi;colon"]:
            with pytest.raises(sqlite3.IntegrityError):
                with db.write_tx() as conn:
                    conn.execute(
                        "INSERT INTO clients(id, trust_ceiling, created_at) VALUES (?, 'agent', '2026-01-01T00:00:00Z')",
                        (bad_client,),
                    )
    finally:
        db.close()


def test_cas_conflict_full_atomic_rollback(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    _seed_agent_client(db)
    try:
        r1 = write_event_and_assertions(
            db,
            _agent(),
            body="init k1",
            scope="acme-api",
            assertions=[{"key": "db.schema", "op": "set", "value": "v1", "expected_seq": 0}],
        )
        assert r1["assertions"][0]["status"] == "applied"
        k1_seq = r1["assertions"][0]["asserted_seq"]

        ro = db.open_ro()
        count_before = ro.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        ro.close()

        # First assert valid (k2 new), second fails CAS (stale expected_seq=0 for db.schema) -> FULL ROLLBACK!
        r2 = write_event_and_assertions(
            db,
            _agent(),
            body="must not persist on conflict",
            scope="acme-api",
            assertions=[
                {"key": "db.pool", "op": "set", "value": 10, "expected_seq": 0},
                {"key": "db.schema", "op": "set", "value": "v2", "expected_seq": 0},
            ],
        )
        assert r2["error"] == "cas_conflict"
        assert r2["conflicts"][0]["key"] == "db.schema"
        assert r2["conflicts"][0]["actual_seq"] == k1_seq

        ro = db.open_ro()
        count_after = ro.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        pool_row = ro.execute("SELECT * FROM facts WHERE key = 'db.pool'").fetchone()
        ro.close()
        assert count_after == count_before
        assert pool_row is None
    finally:
        db.close()


def test_supersession_chain_head_only_and_fork_rejection(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    _seed_agent_client(db)
    try:
        r1 = write_event_and_assertions(db, _agent(), body="v1 config", scope="acme-api", kind="decision")
        r2 = write_event_and_assertions(
            db, _agent(), body="v2 config", scope="acme-api", kind="decision", supersedes_seq=r1["seq"]
        )
        assert r2["superseded_applied"] is True

        # Fork attempt against non-head r1 MUST fail with not_chain_head and return latest_seq=r2["seq"] (M6)
        with pytest.raises(MemdError) as exc_info:
            write_event_and_assertions(
                db, _agent(), body="forked v2b", scope="acme-api", kind="decision", supersedes_seq=r1["seq"]
            )
        assert exc_info.value.code == "not_chain_head"
        assert exc_info.value.details["latest_seq"] == r2["seq"]

        # Valid chain extension on r2 succeeds and updates r1 -> r3
        r3 = write_event_and_assertions(
            db, _agent(), body="v3 config", scope="acme-api", kind="decision", supersedes_seq=r2["seq"]
        )
        ro = db.open_ro()
        sup_r1 = ro.execute("SELECT latest_seq FROM event_supersessions WHERE old_seq = ?", (r1["seq"],)).fetchone()
        ro.close()
        assert int(sup_r1["latest_seq"]) == r3["seq"]
    finally:
        db.close()


def test_dedupe_split_and_similar_keys(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    _seed_agent_client(db)
    try:
        r1 = write_event_and_assertions(
            db, _agent(), body="duplicate note text", scope="acme-api", subject="billing.tax"
        )
        r2 = write_event_and_assertions(
            db,
            _agent(),
            body="duplicate note text",
            scope="acme-api",
            subject="billing.tax",
            assertions=[{"key": "billing.tax_rate", "op": "set", "value": 0.1}],
        )
        assert r2["deduplicated"] is True
        assert r2["seq"] == r1["seq"]
        assert r2["assertions"][0]["status"] == "applied"

        # Similar key warning
        r3 = write_event_and_assertions(
            db,
            _agent(),
            body="another note",
            scope="acme-api",
            assertions=[{"key": "billing.tax_rates", "op": "set", "value": 0.12}],
        )
        assert "billing.tax_rate" in r3["assertions"][0].get("similar_keys", [])

        # >16 KB body splits into parent_seq parts cleanly
        huge = ("line of text for splitting\n" * 800)
        assert len(huge) > 16384
        r4 = write_event_and_assertions(db, _agent(), body=huge, scope="acme-api")
        ro = db.open_ro()
        parts = ro.execute("SELECT COUNT(*) FROM events WHERE parent_seq = ?", (r4["seq"],)).fetchone()[0]
        ro.close()
        assert parts >= 1
    finally:
        db.close()
