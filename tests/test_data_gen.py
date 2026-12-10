"""Tests proving deterministic reproducibility and schema validity of data_gen."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Allow running `pytest` directly without requiring an editable install.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matcher.data_gen import generate_dataset  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _parse_utc(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def test_two_runs_with_seed_42_are_byte_identical(tmp_path: Path) -> None:
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"

    files1 = generate_dataset(output_dir=run1, seed=42)
    files2 = generate_dataset(output_dir=run2, seed=42)

    for key in ("candidates", "jobs", "outcomes"):
        bytes1 = files1[key].read_bytes()
        bytes2 = files2[key].read_bytes()
        assert bytes1 == bytes2, f"{key}.jsonl differed between identical seed=42 runs"
        assert hashlib.sha256(bytes1).hexdigest() == hashlib.sha256(bytes2).hexdigest()


def test_different_seed_changes_output(tmp_path: Path) -> None:
    run_a = tmp_path / "seed42"
    run_b = tmp_path / "seed99"

    files_a = generate_dataset(output_dir=run_a, seed=42)
    files_b = generate_dataset(output_dir=run_b, seed=99)

    assert files_a["candidates"].read_bytes() != files_b["candidates"].read_bytes()


def test_counts_schemas_messiness_and_six_month_span(tmp_path: Path) -> None:
    files = generate_dataset(output_dir=tmp_path, seed=42)

    candidates = _read_jsonl(files["candidates"])
    jobs = _read_jsonl(files["jobs"])
    outcomes = _read_jsonl(files["outcomes"])

    assert len(candidates) == 300
    assert len(jobs) == 60
    assert len(outcomes) == 1200

    candidate_keys = {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"}
    job_keys = {"job_id", "title", "required_skills", "preferred_skills", "created_at"}
    outcome_keys = {"candidate_id", "job_id", "applied_at", "shortlisted"}

    assert all(set(c.keys()) == candidate_keys for c in candidates)
    assert all(set(j.keys()) == job_keys for j in jobs)
    assert all(set(o.keys()) == outcome_keys for o in outcomes)

    candidate_ids = {c["candidate_id"] for c in candidates}
    job_created = {j["job_id"]: _parse_utc(j["created_at"]) for j in jobs}
    assert len(candidate_ids) == 300
    assert len(job_created) == 60

    # Verify foreign keys, unique applications, binary label, and 6-month timestamp span.
    pairs = set()
    applied_dates = []
    labels = set()
    for row in outcomes:
        assert row["candidate_id"] in candidate_ids
        assert row["job_id"] in job_created
        assert row["shortlisted"] in (0, 1)
        labels.add(row["shortlisted"])
        pairs.add((row["candidate_id"], row["job_id"]))
        applied_dt = _parse_utc(row["applied_at"])
        assert applied_dt >= job_created[row["job_id"]]
        applied_dates.append(applied_dt)

    assert len(pairs) == 1200
    assert labels == {0, 1}
    assert (max(applied_dates) - min(applied_dates)) >= timedelta(days=170)

    # Verify realistic messiness (mixed casing/whitespace + aliases) and sparse fresh-grad profiles.
    all_skills = [
        skill
        for c in candidates
        for skill in c["raw_skills"]
    ] + [
        skill
        for j in jobs
        for skill in (*j["required_skills"], *j["preferred_skills"])
    ]
    assert any(s != s.strip() or s != s.lower() for s in all_skills)
    assert any(s.strip().lower() in ("nodejs", "node.js", "node js") for s in all_skills)
    assert any(s.strip().lower() in ("sklearn", "scikit-learn") for s in all_skills)

    fresh_grads = [c for c in candidates if c["years_exp"] == 0.0 and len(c["raw_skills"]) <= 3]
    assert len(fresh_grads) >= 15
