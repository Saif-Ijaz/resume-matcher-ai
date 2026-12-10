"""Seeded synthetic dataset generator for Resume Matcher AI.

Generates deterministic, CPU-only JSONL datasets for candidates, job postings,
and 6 months of application outcomes with realistic skill messiness and sparse
fresh-graduate profiles.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_SEED = 42
DEFAULT_NUM_CANDIDATES = 300
DEFAULT_NUM_JOBS = 60
DEFAULT_NUM_OUTCOMES = 1200

# Fixed UTC time window spanning 6 months (June 1, 2026 -> Dec 1, 2026)
# so outputs remain byte-identical regardless of when or where the script runs.
WINDOW_START = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 12, 1, 23, 59, 59, tzinfo=timezone.utc)

CITIES: tuple[str, ...] = (
    "Lahore",
    "Karachi",
    "Islamabad",
    "Rawalpindi",
    "Faisalabad",
    "Multan",
    "Peshawar",
    "Remote",
)

SKILL_VARIANTS: dict[str, tuple[str, ...]] = {
    "python": ("Python", "python ", "PYTHON", "Python3", " python"),
    "nodejs": ("Node.js", "NodeJS", "nodejs", "node.js ", "Node JS"),
    "typescript": ("TypeScript", "typescript", "TS", "type script"),
    "javascript": ("JavaScript", "javascript", "JS", "js "),
    "react": ("React", "React.js", "ReactJS", "react ", "reactjs"),
    "fastapi": ("FastAPI", "fastapi", "fast api", "Fast API "),
    "postgresql": ("PostgreSQL", "Postgres", "postgres ", "PSQL", "postgresql"),
    "scikit-learn": ("scikit-learn", "sklearn", "Scikit-Learn", "SKLearn "),
    "pytorch": ("PyTorch", "pytorch", "Py Torch", "torch"),
    "tensorflow": ("TensorFlow", "tensorflow", "TF", "Tensor Flow"),
    "docker": ("Docker", "docker ", "DOCKER", "docker-compose"),
    "kubernetes": ("Kubernetes", "k8s", "K8S", "kubernetes "),
    "aws": ("AWS", "aws", "Amazon Web Services", "AWS "),
    "sql": ("SQL", "sql", "Sql ", "MySQL", "SQLite"),
    "pandas": ("Pandas", "pandas", "pandas ", "PANDAS"),
    "git": ("Git", "git", "GitHub", "git "),
    "nlp": ("NLP", "nlp", "Natural Language Processing", "nlp "),
    "linux": ("Linux", "linux", "Ubuntu", "Bash/Linux"),
    "mlops": ("MLOps", "mlops", "ML Ops", "CI/CD"),
    "rest_api": ("REST API", "REST", "rest apis", "RESTful APIs"),
}

ROLE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "title": "Machine Learning Engineer",
        "core": ("python", "scikit-learn", "pandas", "sql"),
        "optional": ("pytorch", "tensorflow", "docker", "fastapi", "mlops", "aws"),
        "min_exp": 2.0,
    },
    {
        "title": "Junior Python & AI Developer",
        "core": ("python", "sql", "git"),
        "optional": ("fastapi", "pandas", "scikit-learn", "rest_api", "docker"),
        "min_exp": 0.0,
    },
    {
        "title": "Backend Engineer (FastAPI)",
        "core": ("python", "fastapi", "postgresql", "rest_api"),
        "optional": ("docker", "kubernetes", "aws", "git", "linux"),
        "min_exp": 1.5,
    },
    {
        "title": "Full-Stack Engineer",
        "core": ("javascript", "nodejs", "react", "sql"),
        "optional": ("typescript", "postgresql", "docker", "rest_api", "git"),
        "min_exp": 1.5,
    },
    {
        "title": "Applied NLP Engineer",
        "core": ("python", "nlp", "pytorch", "scikit-learn"),
        "optional": ("fastapi", "pandas", "docker", "aws", "git"),
        "min_exp": 2.0,
    },
    {
        "title": "Data Scientist",
        "core": ("python", "pandas", "sql", "scikit-learn"),
        "optional": ("tensorflow", "pytorch", "nlp", "aws", "git"),
        "min_exp": 1.0,
    },
    {
        "title": "MLOps & Cloud Engineer",
        "core": ("python", "docker", "kubernetes", "linux"),
        "optional": ("aws", "mlops", "fastapi", "postgresql", "git"),
        "min_exp": 2.5,
    },
    {
        "title": "Graduate Software Engineer",
        "core": ("python", "git", "sql"),
        "optional": ("javascript", "nodejs", "react", "linux", "rest_api"),
        "min_exp": 0.0,
    },
)

CANDIDATE_TRACKS: tuple[tuple[str, ...], ...] = (
    ("python", "scikit-learn", "pandas", "sql", "pytorch", "fastapi", "docker", "git"),
    ("python", "nlp", "pytorch", "tensorflow", "pandas", "scikit-learn", "aws", "mlops"),
    ("python", "fastapi", "postgresql", "docker", "rest_api", "linux", "git", "aws"),
    ("javascript", "typescript", "nodejs", "react", "postgresql", "rest_api", "docker", "git"),
    ("python", "docker", "kubernetes", "aws", "linux", "mlops", "postgresql", "git"),
)

VARIANT_TO_CANONICAL: dict[str, str] = {
    variant.strip().lower(): canonical
    for canonical, variants in SKILL_VARIANTS.items()
    for variant in variants
}


def _format_utc(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonicalize(skill: str) -> str:
    return VARIANT_TO_CANONICAL.get(skill.strip().lower(), skill.strip().lower())


def _messy_skills(rng: random.Random, canonical_skills: list[str]) -> list[str]:
    return [rng.choice(SKILL_VARIANTS[skill]) for skill in canonical_skills]


def _build_resume_text(
    rng: random.Random,
    city: str,
    years_exp: float,
    raw_skills: list[str],
    is_sparse: bool,
) -> str:
    skills_str = ", ".join(s.strip() for s in raw_skills)
    if is_sparse:
        templates = (
            f"Fresh grad in {city}. Skills: {skills_str}.",
            f"Entry-level applicant ({city}). Familiar with {skills_str or 'coding basics'}.",
            f"{city} CS student. Coursework in {skills_str}.",
        )
        return rng.choice(templates)

    if years_exp == 1.0:
        exp_label = "1 year"
    elif years_exp == int(years_exp):
        exp_label = f"{int(years_exp)} years"
    else:
        exp_label = f"{years_exp:.1f} years"
    highlights = (
        f"Built production services and data pipelines using {skills_str}.",
        f"Hands-on experience delivering APIs and ML workflows with {skills_str}.",
        f"Worked on backend systems, testing, and model evaluation ({skills_str}).",
    )
    return (
        f"Software & AI engineer based in {city} with {exp_label} of experience. "
        f"{rng.choice(highlights)}"
    )


def generate_candidates(rng: random.Random, count: int = DEFAULT_NUM_CANDIDATES) -> list[dict[str, Any]]:
    """Generate synthetic candidate profiles including sparse fresh-grad records."""
    candidates: list[dict[str, Any]] = []
    for idx in range(1, count + 1):
        candidate_id = f"cand_{idx:04d}"
        city = rng.choice(CITIES)
        is_sparse = rng.random() < 0.22
        track = rng.choice(CANDIDATE_TRACKS)

        if is_sparse:
            years_exp = rng.choice((0.0, 0.0, 0.5))
            num_skills = rng.randint(1, 3)
            chosen = rng.sample(track, k=num_skills)
        else:
            years_exp = round(rng.choice((1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0)), 1)
            num_skills = rng.randint(4, min(7, len(track)))
            chosen = rng.sample(track, k=num_skills)
            if rng.random() < 0.35:
                extra = rng.choice(tuple(SKILL_VARIANTS.keys()))
                if extra not in chosen:
                    chosen.append(extra)

        raw_skills = _messy_skills(rng, chosen)
        resume_text = _build_resume_text(rng, city, years_exp, raw_skills, is_sparse)
        candidates.append(
            {
                "candidate_id": candidate_id,
                "city": city,
                "years_exp": years_exp,
                "raw_skills": raw_skills,
                "resume_text": resume_text,
            }
        )
    return candidates


def generate_jobs(rng: random.Random, count: int = DEFAULT_NUM_JOBS) -> list[dict[str, Any]]:
    """Generate synthetic job postings with messy skill variants and UTC timestamps."""
    jobs: list[dict[str, Any]] = []
    max_creation_offset = int(timedelta(days=120).total_seconds())

    for idx in range(1, count + 1):
        job_id = f"job_{idx:04d}"
        template = ROLE_TEMPLATES[(idx - 1) % len(ROLE_TEMPLATES)]
        core_pool = list(template["core"])
        opt_pool = list(template["optional"])

        req_count = rng.randint(2, len(core_pool))
        req_canonical = rng.sample(core_pool, k=req_count)
        pref_count = rng.randint(2, min(4, len(opt_pool)))
        pref_canonical = rng.sample(opt_pool, k=pref_count)

        # Ensure first batch of jobs opens near WINDOW_START so outcomes span all 6 months.
        if idx <= 10:
            offset_sec = rng.randint(0, int(timedelta(days=7).total_seconds()))
        else:
            offset_sec = rng.randint(0, max_creation_offset)
        created_at = WINDOW_START + timedelta(seconds=offset_sec)

        jobs.append(
            {
                "job_id": job_id,
                "title": template["title"],
                "required_skills": _messy_skills(rng, req_canonical),
                "preferred_skills": _messy_skills(rng, pref_canonical),
                "created_at": _format_utc(created_at),
                "_min_exp": template["min_exp"],
            }
        )
    return jobs


def generate_outcomes(
    rng: random.Random,
    candidates: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    count: int = DEFAULT_NUM_OUTCOMES,
) -> list[dict[str, Any]]:
    """Generate unique application outcomes spanning 6 months of UTC timestamps."""
    max_pairs = len(candidates) * len(jobs)
    if count > max_pairs:
        raise ValueError(f"Requested {count} outcomes, but only {max_pairs} unique pairs exist.")

    cand_by_id = {c["candidate_id"]: c for c in candidates}
    job_by_id = {j["job_id"]: j for j in jobs}
    job_created = {
        j["job_id"]: datetime.strptime(j["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        for j in jobs
    }

    cand_skills = {
        c["candidate_id"]: {_canonicalize(s) for s in c["raw_skills"]}
        for c in candidates
    }
    job_req = {
        j["job_id"]: {_canonicalize(s) for s in j["required_skills"]}
        for j in jobs
    }
    job_pref = {
        j["job_id"]: {_canonicalize(s) for s in j["preferred_skills"]}
        for j in jobs
    }

    all_pairs = [(c["candidate_id"], j["job_id"]) for c in candidates for j in jobs]
    selected_pairs = rng.sample(all_pairs, k=count)
    early_job_ids = {
        j["job_id"]
        for j in jobs
        if job_created[j["job_id"]] <= WINDOW_START + timedelta(days=7)
    }
    first_early_idx = next(
        (i for i, (_, jid) in enumerate(selected_pairs) if jid in early_job_ids),
        None,
    )

    outcomes: list[dict[str, Any]] = []
    for idx, (candidate_id, job_id) in enumerate(selected_pairs):
        start_dt = job_created[job_id]
        span_seconds = max(1, int((WINDOW_END - start_dt).total_seconds()))

        # Anchor one early-job application near WINDOW_START and one near WINDOW_END
        # so the 1,200 outcomes always span the full 6-month window.
        if idx == first_early_idx:
            applied_dt = start_dt + timedelta(hours=rng.randint(1, 24))
        elif idx == 0 or (idx == 1 and first_early_idx == 0):
            applied_dt = WINDOW_END - timedelta(hours=rng.randint(1, 24))
        else:
            applied_dt = start_dt + timedelta(seconds=rng.randint(0, span_seconds))

        if applied_dt > WINDOW_END:
            applied_dt = WINDOW_END

        c_skills = cand_skills[candidate_id]
        req = job_req[job_id]
        pref = job_pref[job_id]
        req_ratio = len(c_skills & req) / max(1, len(req))
        pref_ratio = len(c_skills & pref) / max(1, len(pref))
        exp_gap = cand_by_id[candidate_id]["years_exp"] - job_by_id[job_id]["_min_exp"]
        exp_score = 0.2 if exp_gap >= 0 else -0.15

        score = 0.65 * req_ratio + 0.25 * pref_ratio + exp_score + rng.uniform(-0.12, 0.12)
        shortlisted = 1 if score >= 0.48 else 0

        outcomes.append(
            {
                "candidate_id": candidate_id,
                "job_id": job_id,
                "applied_at": _format_utc(applied_dt),
                "shortlisted": shortlisted,
            }
        )

    outcomes.sort(key=lambda r: (r["applied_at"], r["candidate_id"], r["job_id"]))
    return outcomes


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_dataset(
    output_dir: Path | str = Path("data/synthetic"),
    seed: int = DEFAULT_SEED,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    num_jobs: int = DEFAULT_NUM_JOBS,
    num_outcomes: int = DEFAULT_NUM_OUTCOMES,
) -> dict[str, Path]:
    """Generate candidates.jsonl, jobs.jsonl, and outcomes.jsonl deterministically."""
    rng = random.Random(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    candidates = generate_candidates(rng, count=num_candidates)
    jobs_raw = generate_jobs(rng, count=num_jobs)
    outcomes = generate_outcomes(rng, candidates, jobs_raw, count=num_outcomes)

    # Strip internal scoring helper field before serialization
    jobs = [{k: v for k, v in job.items() if not k.startswith("_")} for job in jobs_raw]

    files = {
        "candidates": out_path / "candidates.jsonl",
        "jobs": out_path / "jobs.jsonl",
        "outcomes": out_path / "outcomes.jsonl",
    }
    _write_jsonl(files["candidates"], candidates)
    _write_jsonl(files["jobs"], jobs)
    _write_jsonl(files["outcomes"], outcomes)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic data for Resume Matcher AI."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic"),
        help="Target directory for generated JSONL files",
    )
    parser.add_argument("--candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--jobs", type=int, default=DEFAULT_NUM_JOBS)
    parser.add_argument("--outcomes", type=int, default=DEFAULT_NUM_OUTCOMES)
    args = parser.parse_args(argv)

    files = generate_dataset(
        output_dir=args.output_dir,
        seed=args.seed,
        num_candidates=args.candidates,
        num_jobs=args.jobs,
        num_outcomes=args.outcomes,
    )
    print(
        f"Generated synthetic dataset (seed={args.seed}) in {args.output_dir}: "
        f"{', '.join(p.name for p in files.values())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
