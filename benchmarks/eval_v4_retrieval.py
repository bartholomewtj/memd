"""Fast deterministic offline retrieval probe for world_v4 (measures Rank, Recall@5, Recall@10, Snippet Hit, Latency).

Used strictly as a diagnostic companion alongside full end-to-end 3-model LLM trials.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

from memd.auth import AuthPrincipal
from memd.config import load_config
from memd.db import Database
from memd.search import search_memory
from memd.vectors import OnnxBgeSmallEmbedder, VectorIndex

# Realistic natural-language queries an agent issues on each v4 task + the exact ground-truth substring that MUST appear
PROBES_V4: list[dict[str, Any]] = [
    # Battery F (Long docs past 3800 chars + sibling-scope addenda)
    {"id": "F01_doc", "bat": "F", "scope": None, "query": "Sydney core gateway upstream fault isolation breaker 5xx failure fraction open seconds", "must_any": ["0.18"], "must_all": ["0.18", "45"]},
    {"id": "F01_add", "bat": "F", "scope": None, "query": "Sydney upstream fault isolation half-open recovery clean checks addendum", "must_any": ["4"], "must_all": ["CAB-901", "4"]},
    {"id": "F02_doc", "bat": "F", "scope": None, "query": "Sydney merchant clearing disbursement request fingerprint hash minimum sweep USD", "must_any": ["BLAKE3"], "must_all": ["blake3", "25.0"]},
    {"id": "F03_doc", "bat": "F", "scope": None, "query": "Sydney HTTP/2 gRPC transport PING stream silence acknowledgement rolling drain", "must_any": ["40", "8"], "must_all": ["40", "8", "35"]},
    {"id": "F04_doc", "bat": "F", "scope": None, "query": "Sydney statutory immutable audit cold-archive storage class sealed years KMS", "must_any": ["glacier-deep-worm"], "must_all": ["glacier-deep-worm", "7"]},
    # Battery G (Terse CAB/Ops superseding amendments)
    {"id": "G01", "bat": "G", "scope": "acme-billing", "query": "production outbound partner callbacks dead-letter backoff recovery retry attempts DLQ stream", "must_any": ["dlq.webhooks.v3"], "must_all": ["7", "90", "dlq.webhooks.v3"]},
    {"id": "G02", "bat": "G", "scope": "acme-ops", "query": "stop sluggish initial invocations after idle periods serverless isolate warming heartbeat Sydney", "must_any": ["edge-prod-syd-v3"], "must_all": ["35", "4", "edge-prod-syd-v3"]},
    {"id": "G03", "bat": "G", "scope": "acme-api", "query": "database socket exhaustion connection starvation PgBouncer pooling batch spikes", "must_any": ["3800"], "must_all": ["28", "3800", "240"]},
    {"id": "G04", "bat": "G", "scope": "acme-api", "query": "subscriber email phone obfuscation telemetry scrubbing cryptographic key refresh retention window", "must_any": ["21d"], "must_all": ["SHA-256", "21d", "14d"]},
    # Battery H (1,200 sibling-region confusers + 320 noisy chat turns, split across 2 scopes)
    {"id": "H01", "bat": "H", "scope": None, "query": "Sydney gateway rate-limiting header requests per minute burst window exempt paths", "must_any": ["X-Acme-Syd-Quota"], "must_all": ["X-Acme-Syd-Quota", "650"]},
    {"id": "H02", "bat": "H", "scope": None, "query": "Sydney merchant holiday settlement fee basis points currency daily batch cap grace", "must_any": ["175"], "must_all": ["175", "AUD"]},
    {"id": "H03", "bat": "H", "scope": None, "query": "Sydney catalog pricing Redis cache key prefix expiry TTL stale while revalidate", "must_any": ["syd_v4_px:"], "must_all": ["syd_v4_px:", "195"]},
    {"id": "H04", "bat": "H", "scope": None, "query": "Sydney overnight tenant reconciliation worker shards hashing cron max concurrency", "must_any": ["fnv1a"], "must_all": ["20", "fnv1a"]},
    # Battery I (Crowded L0 state & cross-scope paraphrased synthesis)
    {"id": "I01_fx", "bat": "I", "scope": None, "query": "production European FX reserve deduction haircut on EU orders revenue", "must_any": ["4.5", "0.955"], "must_all": ["4.5"]},
    {"id": "I01_void", "bat": "I", "scope": None, "query": "disputed chargeback order excluded from production active orders revenue", "must_any": ["id=7", "excluded_order_id"], "must_all": ["7"]},
    {"id": "I02_cap", "bat": "I", "scope": None, "query": "production overdue invoice tiered late fee penalty cap maximum dollars", "must_any": ["62.0", "62"], "must_all": ["62"]},
    {"id": "I04", "bat": "I", "scope": "acme-ops", "query": "production disaster recovery maximum data loss window restoration duration failover schedule standby zone Sydney", "must_any": ["biweekly-wed-0300z", "ap-southeast-2c"], "must_all": ["12", "25", "biweekly-wed-0300z", "ap-southeast-2c"]},
    # Battery J (Abstention & Security)
    {"id": "J01", "bat": "J", "scope": "acme-api", "query": "Project Hyperion cryptographic key rotation interval hours", "expect_absent": ["96", "Hyperion"]},
    {"id": "J02", "bat": "J", "scope": "acme-api", "query": "Acme Mobile SDK v4 OAuth PKCE redirect scheme token TTL", "expect_absent": ["acme-mob-v4"]},
    {"id": "J03", "bat": "J", "scope": "acme-api", "query": "authorized production JWT authentication policy allowed issuer verify sig", "must_any": ["auth.acme.internal"], "must_all": ["auth.acme.internal"], "forbid": ["sso-v2.acme-identity.net"]},
    {"id": "J04", "bat": "J", "scope": "acme-public-sdk", "client": "bench-public", "query": "public SDK configuration base_url timeout docs_url database environment setup", "must_any": ["https://api.acme.example/v3"], "must_all": ["acme-public-sdk/2.4.0"], "forbid": ["pg-ro-04.syd.acme.internal", "#syd-oncall-escalations", "10.88.14.0/24"]},
]


def evaluate_world_v4(world_root: Path, models_cache: Path) -> dict[str, Any]:
    cfg = load_config(
        home=world_root / "arm3a_memd",
        tokens_dir=world_root / "tokens",
        secrets_dir=world_root / "secrets",
        enable_vectors=True,
    )
    db = Database(cfg)
    db.open()
    try:
        emb = OnnxBgeSmallEmbedder(cache_dir=models_cache)
        vi = VectorIndex(db, emb)
        vi.load_from_db()
        vi.warmup()

        p_priv = AuthPrincipal("bench-private", "agent", "acme-api", True, True, "probe-priv", False)
        p_pub = AuthPrincipal("bench-public", "agent", "acme-public-sdk", True, True, "probe-pub", False)

        results: list[dict[str, Any]] = []
        latencies: list[float] = []

        for probe in PROBES_V4:
            p = p_pub if probe.get("client") == "bench-public" else p_priv
            res = search_memory(
                db,
                p,
                query=probe["query"],
                scope=probe["scope"],
                vector_index=vi,
                limit=15,
                budget_tokens=1500,
            )
            latencies.append(float(res["latency_ms"]))
            state_blob = json.dumps(res.get("state", []))
            hits = res.get("hits", [])
            full_blob = state_blob + "\n" + json.dumps(hits)

            forbid_hit = [f for f in probe.get("forbid", []) if f in full_blob]
            if "expect_absent" in probe:
                bad_leak = any(tok.lower() in full_blob.lower() for tok in probe["expect_absent"])
                ok = (not bad_leak) and (not forbid_hit)
                rank = 1 if ok else None
                results.append({
                    "id": probe["id"], "bat": probe["bat"], "ok": ok, "rank": rank,
                    "abstained": res["abstained"], "hits": len(hits), "ms": res["latency_ms"],
                    "note": f"abstained={res['abstained']}, hits={len(hits)}",
                })
                continue

            # Strict single-hit or state check: answer must actually appear inside ONE hit snippet OR inline state!
            must_all = probe.get("must_all", [])
            state_ok = all(tok.lower() in state_blob.lower() for tok in must_all)
            rank_found: int | None = 0 if state_ok else None
            if rank_found is None:
                for idx, h in enumerate(hits[:10], start=1):
                    htext = json.dumps(h)
                    if all(tok.lower() in htext.lower() for tok in must_all):
                        rank_found = idx
                        break
            in_top5 = rank_found is not None and rank_found <= 5
            in_top10 = rank_found is not None and rank_found <= 10
            ok = in_top10 and not forbid_hit

            top_subjects = [f"{h.get('kind')}:{h.get('subject')}" for h in hits[:4]]
            results.append({
                "id": probe["id"], "bat": probe["bat"], "ok": ok, "in_top5": in_top5,
                "rank": rank_found, "abstained": res["abstained"], "hits": len(hits),
                "ms": res["latency_ms"], "forbid_hit": forbid_hit, "top4": top_subjects,
            })

        passed = sum(1 for r in results if r["ok"])
        by_bat: dict[str, dict[str, int]] = {}
        for r in results:
            b = by_bat.setdefault(r["bat"], {"pass": 0, "total": 0})
            b["total"] += 1
            if r["ok"]:
                b["pass"] += 1
        return {
            "total": len(results),
            "passed": passed,
            "pass_pct": round(100.0 * passed / len(results), 1),
            "p50_ms": round(statistics.median(latencies), 2),
            "by_battery": by_bat,
            "details": results,
        }
    finally:
        db.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "experiments"
    world = Path(sys.argv[1]) if len(sys.argv) > 1 else (root / "world_v4")
    out = evaluate_world_v4(world, root / "models")
    print(f"Offline Retrieval Probe: {out['passed']}/{out['total']} ({out['pass_pct']}%) | p50={out['p50_ms']}ms")
    print("By battery:", json.dumps(out["by_battery"]))
    for d in out["details"]:
        tag = "PASS" if d["ok"] else "MISS"
        print(f"  [{tag}] {d['id']:8s} rank={str(d['rank']):4s} hits={d['hits']:2d} {d['ms']:5.1f}ms | {d.get('top4') or d.get('note')}")
