"""Deterministic unit tests for HybridMatcher config, guardrails, bounds, and Golden Eval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matcher.ranking import HybridMatcher, load_matcher_config  # noqa: E402
from matcher.ranking.evaluate import evaluate_golden_benchmark, verify_golden_checksum  # noqa: E402


def test_config_loads_and_rejects_invalid_weight_sum(tmp_path: Path) -> None:
    cfg = load_matcher_config()
    assert pytest.approx(sum(cfg["weights"].values()), abs=1e-6) == 1.0

    bad_cfg = tmp_path / "bad_weights.json"
    bad_cfg.write_text(
        json.dumps({"weights": {"mandatory": 0.5, "preferred": 0.5, "semantic": 0.5, "experience": 0.0}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_matcher_config(bad_cfg)


def test_mandatory_skill_cap_enforced_below_half_coverage() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "job_cap_test",
        "title": "Senior Python FastAPI Engineer",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
        "preferred_skills": ["Kubernetes", "AWS", "Pytest", "Redis"],
        "min_exp": 2.0,
    }
    # Only 1/4 required skills (25% < 50%), even with all preferred skills, matching text, and 8 yrs exp.
    candidate = {
        "candidate_id": "cand_cap_test",
        "years_exp": 8.0,
        "raw_skills": ["Python", "Kubernetes", "AWS", "Pytest", "Redis"],
        "resume_text": "Senior Python engineer using Kubernetes, AWS, Pytest, and Redis.",
    }
    res = matcher.score_pair(candidate, job)
    assert res["cap_applied"] is True
    assert res["score"] <= 55.0
    assert res["matched_required"] == ["python"]
    assert res["missing_required"] == ["docker", "fastapi", "postgresql"]


def test_cap_not_applied_at_fifty_percent_mandatory_coverage() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "job_nocap",
        "title": "Python FastAPI Backend",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
        "preferred_skills": ["Pytest", "AWS"],
        "min_exp": 2.0,
    }
    candidate = {
        "candidate_id": "cand_nocap",
        "years_exp": 4.0,
        "raw_skills": ["Python", "FastAPI", "Pytest", "AWS"],
        "resume_text": "Python FastAPI Backend engineer with Pytest and AWS deployment.",
    }
    res = matcher.score_pair(candidate, job)
    assert res["cap_applied"] is False
    assert res["score"] > 55.0


@pytest.mark.parametrize(
    ("cand_skills", "resume", "years"),
    [
        ([], "", 0.0),
        (["Python", "FastAPI", "SQL", "Docker"], "Python FastAPI SQL Docker backend developer.", 5.0),
        (["Java", "Spring Boot"], "Enterprise Java developer.", 10.0),
    ],
)
def test_score_and_component_breakdown_strictly_bounded(
    cand_skills: list[str],
    resume: str,
    years: float,
) -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "job_bounds",
        "title": "Python FastAPI Engineer",
        "required_skills": ["Python", "FastAPI"],
        "preferred_skills": ["SQL", "Docker"],
        "min_exp": 2.0,
    }
    cand = {
        "candidate_id": "cand_bounds",
        "years_exp": years,
        "raw_skills": cand_skills,
        "resume_text": resume,
    }
    res = matcher.score_pair(cand, job)
    assert 0.0 <= res["score"] <= 100.0
    assert set(res["score_breakdown"].keys()) == {"mandatory", "preferred", "semantic", "experience"}
    for val in res["score_breakdown"].values():
        assert 0.0 <= val <= 100.0


def test_messy_aliases_normalize_and_match_required_skills() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "job_alias",
        "title": "Full-Stack ML Developer",
        "required_skills": ["Node.js", "Vue.js", "scikit-learn", "PostgreSQL"],
        "preferred_skills": ["Docker"],
        "min_exp": 1.0,
    }
    cand = {
        "candidate_id": "cand_alias",
        "years_exp": 2.0,
        "raw_skills": ["NodeJS", "Vue 3", "sklearn", "psql", "docker "],
        "resume_text": "Built full-stack ML services.",
    }
    res = matcher.score_pair(cand, job)
    assert res["matched_required"] == ["nodejs", "postgresql", "scikit-learn", "vue"]
    assert res["missing_required"] == []
    assert res["cap_applied"] is False
    assert res["score"] >= 85.0


def test_ranking_is_deterministic_across_runs() -> None:
    matcher = HybridMatcher()
    job = {
        "job_id": "job_rank",
        "title": "Python Backend Engineer",
        "required_skills": ["Python", "FastAPI", "PostgreSQL"],
        "preferred_skills": ["Docker"],
        "min_exp": 1.0,
    }
    candidates = [
        {"candidate_id": "c_hard_neg", "years_exp": 4.0, "raw_skills": ["Java", "Spring Boot"], "resume_text": "Backend Engineer in Java."},
        {"candidate_id": "c_strong", "years_exp": 2.0, "raw_skills": ["Python", "FastAPI", "PostgreSQL"], "resume_text": "Python FastAPI Postgres APIs."},
        {"candidate_id": "c_partial", "years_exp": 1.0, "raw_skills": ["Python", "Pandas"], "resume_text": "Python data scripts."},
    ]
    run1 = matcher.rank_candidates(job, candidates)
    run2 = matcher.rank_candidates(job, candidates)
    assert run1 == run2
    assert [r["candidate_id"] for r in run1] == ["c_strong", "c_partial", "c_hard_neg"]


def test_golden_eval_checksum_and_hybrid_outperforms_baseline() -> None:
    verify_golden_checksum()
    report = evaluate_golden_benchmark()
    assert report["num_pairs"] == 120
    assert report["hybrid"]["precision_at_5"] > report["baseline"]["precision_at_5"]
    assert report["hybrid"]["ndcg_at_10"] > report["baseline"]["ndcg_at_10"]


def test_deterministic_only_rollback_flag_disables_tfidf_semantic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATCHER_MODE", "deterministic_only")
    matcher = HybridMatcher()
    res = matcher.score_pair(
        {
            "candidate_id": "rb_1",
            "years_exp": 2.0,
            "raw_skills": ["Python", "FastAPI"],
            "resume_text": "Python FastAPI backend microservice engineer.",
        },
        {
            "job_id": "rb_job",
            "title": "Backend Engineer",
            "required_skills": ["Python", "FastAPI"],
            "preferred_skills": ["Docker"],
            "min_exp": 2.0,
        },
    )
    assert res["score_breakdown"]["semantic"] == 0.0
    assert res["score"] == 65.0
