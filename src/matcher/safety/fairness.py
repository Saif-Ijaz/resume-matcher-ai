"""Four-Fifths (80%) adverse impact fairness evaluator."""

from __future__ import annotations

import math
from typing import Any, Iterable


def evaluate_fairness(records: Iterable[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Compute per-group selection rates and Four-Fifths (80%) adverse impact check."""
    threshold_val = float(threshold)
    counts: dict[str, dict[str, int]] = {}

    for rec in records or ():
        if not isinstance(rec, dict) or "group" not in rec or "score" not in rec:
            continue
        try:
            score_val = float(rec["score"])
        except (TypeError, ValueError):
            continue
        if math.isnan(score_val):
            continue

        group = str(rec["group"])
        bucket = counts.setdefault(group, {"total": 0, "passed": 0})
        bucket["total"] += 1
        if score_val >= threshold_val:
            bucket["passed"] += 1

    selection_rates = {
        group: round(stats["passed"] / stats["total"], 3)
        for group, stats in counts.items()
        if stats["total"] > 0
    }

    if not selection_rates:
        return {
            "selection_rates": {},
            "impact_ratio": 1.0,
            "passes_four_fifths": True,
        }

    rates = list(selection_rates.values())
    max_rate = max(rates)
    min_rate = min(rates)
    impact_ratio = round(min_rate / max_rate, 3) if max_rate > 0 else 1.0

    return {
        "selection_rates": selection_rates,
        "impact_ratio": impact_ratio,
        "passes_four_fifths": impact_ratio >= 0.8,
    }
