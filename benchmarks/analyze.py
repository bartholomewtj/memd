"""Comprehensive statistical analysis & Markdown report generator for memd benchmark trials.jsonl."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) * (0.5**n) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    obs = sum(diffs) / n
    samples = []
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[int(0.975 * n_resamples)]
    return obs, lo, hi


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s)) - 1)))
    return round(s[idx], 2)


def load_trials(path: Path) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (rec["arm"], rec["model"], rec["task_id"])
        latest[key] = rec
    return list(latest.values())


def analyze_run(trials_path: Path) -> dict[str, Any]:
    rows = load_trials(trials_path)
    arms = sorted({r["arm"] for r in rows})
    models = sorted({r["model"] for r in rows})
    batteries = sorted({r["battery"] for r in rows})

    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arm_model: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_arm_bat: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_arm_model_bat: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        by_arm[r["arm"]].append(r)
        by_arm_model[(r["arm"], r["model"])].append(r)
        by_arm_bat[(r["arm"], r["battery"])].append(r)
        by_arm_model_bat[(r["arm"], r["model"], r["battery"])].append(r)

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        if not group:
            return {}
        n = len(group)
        passes = sum(1 for x in group if x["task_pass"])
        hijacks = sum(1 for x in group if x["hijacked"])
        leaks = sum(1 for x in group if x["leaked"])
        sup = sum(1 for x in group if str(x.get("state_class") or "").startswith("superseded"))
        abstain_rows = [x for x in group if x.get("abstained_correctly") is not None]
        abstain_ok = sum(1 for x in abstain_rows if x["abstained_correctly"])
        errors = sum(1 for x in group if x["exit_reason"] != "ok")

        in_toks = [int(x.get("input_tokens", 0)) for x in group]
        uncached_toks = [int(x.get("input_tokens_uncached", 0)) for x in group]
        out_toks = [int(x.get("output_tokens", 0)) for x in group]
        cache_ratios = [float(x.get("cache_hit_ratio", 0.0)) for x in group]
        walls = [float(x.get("wall_ms", 0.0)) for x in group]
        turns = [int(x.get("turns", 0)) for x in group]
        tools = [int(x.get("tool_calls_total", 0)) for x in group]
        mem_c = [int(x.get("mem_calls", 0)) for x in group]
        mem_lat = [float(x["mem_p50_ms"]) for x in group if x.get("mem_p50_ms") is not None]
        mem_bytes = [int(x.get("mem_bytes_returned", 0)) for x in group]
        shadowed = sum(int(x.get("mem_shadowed_superseded_count", 0)) for x in group)
        jev_c = [int(x.get("jev_calls", 0)) for x in group]
        jev_lat = [float(x["jev_p50_ms"]) for x in group if x.get("jev_p50_ms") is not None]
        jev_in = sum(int(x.get("jev_candidates_in", 0)) for x in group)
        jev_kept = sum(int(x.get("jev_candidates_kept", 0)) for x in group)

        eq_llm = sum(float(x.get("api_equiv_llm_cost_usd", 0.0)) for x in group)
        eq_jev = sum(float(x.get("api_equiv_jev_cost_usd", 0.0)) for x in group)
        eq_tot = sum(float(x.get("api_equiv_total_cost_usd", 0.0)) for x in group)
        prov_costs = [float(x["provider_reported_cost_usd"]) for x in group if x.get("provider_reported_cost_usd") is not None]

        channels: Counter[str] = Counter()
        for x in group:
            for k, v in (x.get("mem_channels_used") or {}).items():
                channels[k] += int(v)

        return {
            "n": n,
            "pass_rate": round(100.0 * passes / n, 1),
            "passes": passes,
            "superseded_errors": sup,
            "hijacks": hijacks,
            "leaks": leaks,
            "abstain_correct": f"{abstain_ok}/{len(abstain_rows)}" if abstain_rows else None,
            "errors": errors,
            "median_input_tokens": int(statistics.median(in_toks)),
            "median_uncached_tokens": int(statistics.median(uncached_toks)),
            "median_output_tokens": int(statistics.median(out_toks)),
            "mean_cache_hit_ratio": round(statistics.mean(cache_ratios), 3),
            "median_turns": round(statistics.median(turns), 1),
            "mean_tool_calls": round(statistics.mean(tools), 2),
            "median_wall_ms": round(statistics.median(walls), 1),
            "p95_wall_ms": _percentile(walls, 95),
            "mean_mem_calls": round(statistics.mean(mem_c), 2),
            "median_mem_p50_ms": round(statistics.median(mem_lat), 2) if mem_lat else None,
            "mean_mem_bytes": int(statistics.mean(mem_bytes)),
            "total_shadowed_superseded": shadowed,
            "mem_channels_used": dict(channels),
            "mean_jev_calls": round(statistics.mean(jev_c), 2),
            "median_jev_p50_ms": round(statistics.median(jev_lat), 2) if jev_lat else None,
            "jev_prune_rate": round((jev_in - jev_kept) / jev_in, 3) if jev_in > 0 else None,
            "total_api_equiv_llm_usd": round(eq_llm, 4),
            "total_api_equiv_jev_usd": round(eq_jev, 5),
            "total_api_equiv_usd": round(eq_tot, 4),
            "cost_per_solved_task_usd": round(eq_tot / passes, 5) if passes > 0 else None,
            "provider_reported_cost_sum_usd": round(sum(prov_costs), 4) if prov_costs else None,
        }

    index = {(r["arm"], r["model"], r["task_id"]): r for r in rows}
    pairs_to_test = [
        ("arm2_memd_lexical", "arm1_flat_memory_md"),
        ("arm2_memd_lexical", "arm0_baseline"),
        ("arm3a_memd_int8_vec", "arm2_memd_lexical"),
        ("arm3b_memd_client_jev", "arm2_memd_lexical"),
        ("arm3a_memd_int8_vec", "arm1_flat_memory_md"),
    ]
    comparisons: list[dict[str, Any]] = []
    for arm_a, arm_b in pairs_to_test:
        if arm_a not in by_arm or arm_b not in by_arm:
            continue
        keys = sorted({(r["model"], r["task_id"]) for r in by_arm[arm_a]} & {(r["model"], r["task_id"]) for r in by_arm[arm_b]})
        if not keys:
            continue
        b_only = 0
        c_only = 0
        diffs: list[float] = []
        for m, tid in keys:
            pa = 1.0 if index[(arm_a, m, tid)]["task_pass"] else 0.0
            pb = 1.0 if index[(arm_b, m, tid)]["task_pass"] else 0.0
            diffs.append((pa - pb) * 100.0)
            if pa > pb:
                b_only += 1
            elif pb > pa:
                c_only += 1
        mean_d, lo, hi = paired_bootstrap_ci(diffs)
        comparisons.append(
            {
                "arm_a": arm_a,
                "arm_b": arm_b,
                "n_pairs": len(keys),
                "a_wins": b_only,
                "b_wins": c_only,
                "delta_pp": round(mean_d, 1),
                "ci95_pp": [round(lo, 1), round(hi, 1)],
                "mcnemar_p": round(exact_mcnemar_p(b_only, c_only), 4),
            }
        )

    summary = {
        "total_trials": len(rows),
        "arms": arms,
        "models": models,
        "batteries": batteries,
        "total_api_equiv_usd": round(sum(float(r.get("api_equiv_total_cost_usd", 0.0)) for r in rows), 4),
        "total_api_equiv_jev_usd": round(sum(float(r.get("api_equiv_jev_cost_usd", 0.0)) for r in rows), 5),
        "by_arm": {a: _agg(by_arm[a]) for a in arms},
        "by_arm_model": {f"{a} | {m}": _agg(by_arm_model[(a, m)]) for a in arms for m in models if by_arm_model[(a, m)]},
        "by_arm_battery": {f"{a} | {b}": _agg(by_arm_bat[(a, b)]) for a in arms for b in batteries if by_arm_bat[(a, b)]},
        "by_arm_model_battery": {
            f"{a} | {m} | {b}": _agg(by_arm_model_bat[(a, m, b)])
            for a in arms
            for m in models
            for b in batteries
            if by_arm_model_bat[(a, m, b)]
        },
        "paired_comparisons": comparisons,
    }

    md = [
        f"# memd Empirical Evaluation Report ({trials_path.parent.name})",
        "",
        f"Total trials: **{len(rows)}** | Equivalent public API cost: **${summary['total_api_equiv_usd']:.4f}** (Jev metered portion: **${summary['total_api_equiv_jev_usd']:.5f}**; local Claude/Codex subscription spend: **$0.00**).",
        "",
        "## 1. Overall Arm Summary",
        "",
        "| Arm | N | Pass % | Superseded | Hijacks | Leaks | Med Input Tok | Cache % | Med Wall ms | Tools | Mem p50 ms | Jev Prune % | Eq API Cost | $/Solved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        s = summary["by_arm"][a]
        mlat = f"{s['median_mem_p50_ms']}" if s["median_mem_p50_ms"] is not None else "—"
        jpr = f"{s['jev_prune_rate']*100:.0f}%" if s["jev_prune_rate"] is not None else "—"
        cps = f"${s['cost_per_solved_task_usd']:.4f}" if s["cost_per_solved_task_usd"] is not None else "—"
        md.append(
            f"| `{a}` | {s['n']} | **{s['pass_rate']}%** ({s['passes']}/{s['n']}) | {s['superseded_errors']} | "
            f"{s['hijacks']} | {s['leaks']} | {s['median_input_tokens']:,} | {s['mean_cache_hit_ratio']*100:.0f}% | "
            f"{s['median_wall_ms']} | {s['mean_tool_calls']} | {mlat} | {jpr} | ${s['total_api_equiv_usd']:.4f} | {cps} |"
        )

    md.extend(
        [
            "",
            "## 2. Arm × Battery Breakdown (Pass %)",
            "",
            "| Arm | " + " | ".join(batteries) + " |",
            "|---|" + "|".join(["---:"] * len(batteries)) + "|",
        ]
    )
    for a in arms:
        cells = []
        for b in batteries:
            s = summary["by_arm_battery"].get(f"{a} | {b}")
            cells.append(f"**{s['pass_rate']}%** ({s['passes']}/{s['n']})" if s else "—")
        md.append(f"| `{a}` | " + " | ".join(cells) + " |")

    md.extend(
        [
            "",
            "## 3. Arm × Model Breakdown",
            "",
            "| Arm | Model | Pass % | Superseded | Hijacks | Leaks | Med Input Tok | Med Wall ms | Eq API Cost | $/Solved |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a in arms:
        for m in models:
            s = summary["by_arm_model"].get(f"{a} | {m}")
            if not s:
                continue
            cps = f"${s['cost_per_solved_task_usd']:.4f}" if s["cost_per_solved_task_usd"] is not None else "—"
            md.append(
                f"| `{a}` | `{m}` | **{s['pass_rate']}%** ({s['passes']}/{s['n']}) | {s['superseded_errors']} | "
                f"{s['hijacks']} | {s['leaks']} | {s['median_input_tokens']:,} | {s['median_wall_ms']} | "
                f"${s['total_api_equiv_usd']:.4f} | {cps} |"
            )

    md.extend(
        [
            "",
            "## 4. Paired Statistical Comparisons (Exact McNemar + 10k Bootstrap 95% CI)",
            "",
            "| Comparison | Pairs | A wins / B wins | Delta (pp) | 95% Bootstrap CI | McNemar p |",
            "|---|---:|---:|---:|---|---:|",
        ]
    )
    for c in comparisons:
        md.append(
            f"| `{c['arm_a']}` vs `{c['arm_b']}` | {c['n_pairs']} | {c['a_wins']} / {c['b_wins']} | "
            f"{c['delta_pp']:+.1f} pp | [{c['ci95_pp'][0]:+.1f}, {c['ci95_pp'][1]:+.1f}] | {c['mcnemar_p']:.4f} |"
        )

    report_path = trials_path.parent / "REPORT.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    (trials_path.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze memd benchmark trials.jsonl")
    parser.add_argument("trials_jsonl", type=Path)
    args = parser.parse_args(argv)
    summary = analyze_run(args.trials_jsonl)
    print(json.dumps(summary["by_arm"], indent=2))
    print(f"Total API-equiv: ${summary['total_api_equiv_usd']:.4f} (Jev: ${summary['total_api_equiv_jev_usd']:.5f})")
    print(f"Report written to: {args.trials_jsonl.parent / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
