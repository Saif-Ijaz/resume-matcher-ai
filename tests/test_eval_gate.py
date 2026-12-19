"""Offline Pytest Evaluation Gate enforcing ranking quality thresholds on Golden Eval."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matcher.ranking.evaluate import (  # noqa: E402
    evaluate_golden_benchmark,
    ndcg_at_k,
    precision_at_k,
    verify_golden_checksum,
)


def test_dcg_and_ndcg_formula_exactness() -> None:
    # Ideal ordering [3, 2, 1, 0] -> NDCG@4 == 1.0
    assert ndcg_at_k([3, 2, 1, 0], k=4) == pytest.approx(1.0, abs=1e-9)

    # Reversed ordering [0, 1, 2, 3]: manually verify DCG@4 / IDCG@4
    rels = [0, 1, 2, 3]
    dcg = sum((2**r - 1) / math.log2(rank + 1) for rank, r in enumerate(rels, start=1))
    idcg = sum((2**r - 1) / math.log2(rank + 1) for rank, r in enumerate([3, 2, 1, 0], start=1))
    assert ndcg_at_k(rels, k=4) == pytest.approx(dcg / idcg, abs=1e-9)
    assert ndcg_at_k([0, 0, 0], k=3) == 0.0


def test_precision_at_5_formula() -> None:
    assert precision_at_k([3, 2, 0, 2, 1], k=5, relevant_min=2) == pytest.approx(0.6, abs=1e-9)
    assert precision_at_k([], k=5) == 0.0


def test_golden_eval_sha256_integrity_is_locked() -> None:
    digest = verify_golden_checksum()
    assert len(digest) == 64


def test_offline_ranking_gate_meets_ndcg_and_precision_thresholds() -> None:
    report = evaluate_golden_benchmark()
    hybrid = report["hybrid"]
    baseline = report["baseline"]

    assert hybrid["ndcg_at_10"] >= 0.80
    assert hybrid["precision_at_5"] >= 0.75
    assert hybrid["ndcg_at_10"] > baseline["ndcg_at_10"]
    assert hybrid["precision_at_5"] > baseline["precision_at_5"]


def test_offline_fresh_grad_and_hard_negative_gates() -> None:
    report = evaluate_golden_benchmark()
    hybrid = report["hybrid"]

    assert hybrid["fresh_grad_ndcg_10"] >= 0.80
    assert hybrid["mrr"] >= 0.85
    assert hybrid["hard_neg_fp_rate"] <= 0.10
