"""Scientific measurements on scored items. None of these is a gate.

The directive separates measurement qualification (the >= 90% answer-mass
gate in :mod:`compassays.scoring`) from scientific properties of an assay,
which are reported and never used to reject it:

* ceiling accuracy at the easiest difficulty level;
* the difficulty curve: accuracy and native margin by level, its monotonicity
  and the largest step between adjacent levels (smoothness);
* agreement between two matched conditions, keyed by item: Python vs
  JavaScript (cross-language robustness), identifier renaming or other
  surface variants, raw vs chat channels, or two backends such as Q4_K_M vs
  BF16 (higher-precision agreement);
* minimal-pair consistency.

All functions take lists of :func:`compassays.scoring.score` outputs.
"""
from __future__ import annotations

import math
from statistics import mean


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    rx, ry = _rank(x), _rank(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def _finite(xs):
    return [x for x in xs if x is not None and math.isfinite(x)]


def by_level(scored: list[dict], items: dict) -> dict:
    levels: dict[int, list[dict]] = {}
    for s in scored:
        levels.setdefault(items[s["item_id"]].params["level"], []).append(s)
    rows = {}
    for lv, ss in sorted(levels.items()):
        margins = _finite([s["log_margin"] for s in ss])
        rows[lv] = {
            "n": len(ss),
            "greedy_accuracy": mean(s["greedy_correct"] for s in ss),
            "set_choice_accuracy": mean(s["set_choice_correct"] for s in ss),
            "mean_accepted_mass": mean(s["accepted_mass"] for s in ss),
            "mean_p_correct_conditional": mean(s["p_correct_conditional"] for s in ss),
            "median_log_margin": sorted(margins)[len(margins) // 2] if margins else None,
        }
    return rows


def difficulty_curve(scored: list[dict], items: dict, level_order: list[int] | None = None) -> dict:
    """Accuracy and margin against difficulty level (levels ordered easiest first)."""
    rows = by_level(scored, items)
    order = level_order or sorted(rows)
    acc = [rows[l]["set_choice_accuracy"] for l in order]
    steps = [b - a for a, b in zip(acc, acc[1:])]
    lv_idx, margin = [], []
    for s in scored:
        lv = items[s["item_id"]].params["level"]
        if lv in order and s["log_margin"] is not None and math.isfinite(s["log_margin"]):
            lv_idx.append(order.index(lv))
            margin.append(s["log_margin"])
    return {
        "levels": order, "rows": rows,
        "monotone_nonincreasing": all(d <= 0 for d in steps),
        "largest_adjacent_drop": -min(steps) if steps else 0.0,
        "largest_adjacent_rise": max(steps) if steps else 0.0,
        "spearman_level_vs_margin": spearman([float(x) for x in lv_idx], margin),
        "ceiling_accuracy": acc[0] if acc else None,
        "ceiling_at_least_0_97": (acc[0] >= 0.97) if acc else None,
    }


def agreement(a: list[dict], b: list[dict], key=lambda s: s["item_id"]) -> dict:
    """Matched comparison of two conditions over the same items."""
    A = {key(s): s for s in a}
    B = {key(s): s for s in b}
    common = sorted(set(A) & set(B))
    if not common:
        return {"n": 0}
    ma = [A[k]["log_margin"] for k in common]
    mb = [B[k]["log_margin"] for k in common]
    fin = [(x, y) for x, y in zip(ma, mb) if math.isfinite(x) and math.isfinite(y)]
    return {
        "n": len(common),
        "accuracy_a": mean(A[k]["set_choice_correct"] for k in common),
        "accuracy_b": mean(B[k]["set_choice_correct"] for k in common),
        "accuracy_difference_points": 100 * (mean(A[k]["set_choice_correct"] for k in common)
                                             - mean(B[k]["set_choice_correct"] for k in common)),
        "choice_agreement": mean(A[k]["set_choice"] == B[k]["set_choice"] for k in common),
        "margin_sign_agreement": mean((x > 0) == (y > 0) for x, y in fin) if fin else None,
        "margin_spearman": spearman([x for x, _ in fin], [y for _, y in fin]) if len(fin) > 1 else None,
        "mass_difference_mean": mean(A[k]["accepted_mass"] - B[k]["accepted_mass"] for k in common),
    }


def pair_consistency(scored: list[dict], items: dict) -> dict:
    by_pair: dict[str, dict[str, dict]] = {}
    for s in scored:
        it = items[s["item_id"]]
        by_pair.setdefault(it.pair["pair_id"], {})[it.pair["role"]] = s
    full = [p for p in by_pair.values() if set(p) == {"a", "b"}]
    if not full:
        return {"n_pairs": 0}
    return {
        "n_pairs": len(full),
        "both_correct": mean(p["a"]["set_choice_correct"] and p["b"]["set_choice_correct"] for p in full),
        "exactly_one_correct": mean(p["a"]["set_choice_correct"] != p["b"]["set_choice_correct"] for p in full),
        "same_choice_despite_flip": mean(p["a"]["set_choice"] == p["b"]["set_choice"] for p in full),
    }
