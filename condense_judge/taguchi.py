"""General-purpose Taguchi L4(2^3) Larger-is-Better S/N & main-effects analyzer."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from typing import Any


def sn_larger_is_better(values: list[float]) -> float | None:
    """Compute Taguchi Larger-is-Better Signal-to-Noise ratio in dB."""
    pos = [v for v in values if v > 0]
    if not pos:
        return None
    inv_sq = sum(1.0 / (v * v) for v in pos) / len(pos)
    return -10.0 * math.log10(inv_sq)


def load_telemetry_rows(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            clean = line.strip()
            if clean:
                rows.append(json.loads(clean))
    return rows


def analyze_taguchi(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-run yield, Taguchi S/N ratios (dB), and optimal L4 factor levels."""
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_run[str(r.get("run_id", "default"))].append(r)

    run_summaries: list[dict[str, Any]] = []
    for run_id in sorted(by_run):
        rs = by_run[run_id]
        n = len(rs)
        sub = [x for x in rs if x.get("outcome", "submitted") == "submitted"]
        rel = [x for x in rs if x.get("outcome", "submitted") != "submitted"]
        tot_util = sum(float(x.get("utility", x.get("points", 1.0)) or 0.0) for x in sub)
        tot_tok = sum(float(x.get("est_total_tokens", 0.0) or 0.0) for x in rs)

        u_per_10k = (len(sub) * 10000.0 / tot_tok) if tot_tok > 0 else 0.0
        util_per_10k = (tot_util * 10000.0 / tot_tok) if tot_tok > 0 else 0.0
        unit_yields = [
            10000.0 / float(x["est_total_tokens"])
            for x in sub
            if float(x.get("est_total_tokens") or 0) > 0
        ]
        util_yields = [
            float(x.get("utility", x.get("points", 1.0))) * 10000.0 / float(x["est_total_tokens"])
            for x in sub
            if float(x.get("est_total_tokens") or 0) > 0
        ]

        sn_unit = sn_larger_is_better(unit_yields)
        sn_util = sn_larger_is_better(util_yields)
        run_summaries.append(
            {
                "run_id": run_id,
                "factor_A": rs[0].get("factor_A", "A1"),
                "factor_B": rs[0].get("factor_B", "B1"),
                "factor_C": rs[0].get("factor_C", "C1"),
                "n_docs": n,
                "completed": len(sub),
                "dropped": len(rel),
                "total_utility": round(tot_util, 2),
                "total_tokens": round(tot_tok, 2),
                "docs_per_10k_tokens": round(u_per_10k, 3),
                "utility_per_10k_tokens": round(util_per_10k, 3),
                "sn_run_utility_db": round(20.0 * math.log10(util_per_10k), 2) if util_per_10k > 0 else None,
                "sn_doc_yield_db": round(sn_unit, 2) if sn_unit is not None else None,
                "sn_utility_yield_db": round(sn_util, 2) if sn_util is not None else None,
            }
        )

    factors: dict[str, Any] = {}
    for fkey, l1, l2 in (("factor_A", "A1", "A2"), ("factor_B", "B1", "B2"), ("factor_C", "C1", "C2")):
        g1 = [s for s in run_summaries if s[fkey] == l1]
        g2 = [s for s in run_summaries if s[fkey] == l2]

        def mean_of(grp: list[dict[str, Any]], metric: str) -> float | None:
            vals = [float(x[metric]) for x in grp if x[metric] is not None]
            return round(sum(vals) / len(vals), 3) if vals else None

        u1, u2 = mean_of(g1, "utility_per_10k_tokens"), mean_of(g2, "utility_per_10k_tokens")
        sn1, sn2 = mean_of(g1, "sn_run_utility_db"), mean_of(g2, "sn_run_utility_db")
        winner = l2 if (sn2 or -999.0) > (sn1 or -999.0) else l1
        factors[fkey] = {
            l1: {"utility_per_10k": u1, "sn_utility_db": sn1},
            l2: {"utility_per_10k": u2, "sn_utility_db": sn2},
            "delta_sn_L2_minus_L1": round(sn2 - sn1, 3) if (sn1 is not None and sn2 is not None) else None,
            "winner": winner,
        }

    optimal_combo = "-".join(factors[f]["winner"] for f in ("factor_A", "factor_B", "factor_C"))
    return {"runs": run_summaries, "main_effects": factors, "optimal_combo": optimal_combo}
