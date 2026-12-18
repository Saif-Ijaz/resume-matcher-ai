"""FastAPI microservice exposing health and explainable resume-to-job matching."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request

from matcher.api.schemas import HealthResponse, MatchRequest, MatchResponse, ScoreBreakdown
from matcher.ranking import HybridMatcher
from matcher.taxonomy import SkillNormalizer, get_default_normalizer

SYNTHETIC_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic"


def _load_startup_corpus(normalizer: SkillNormalizer) -> list[str]:
    """Load synthetic corpus docs once at startup for stable IDF weights."""
    docs: list[str] = []
    candidates_path = SYNTHETIC_DIR / "candidates.jsonl"
    jobs_path = SYNTHETIC_DIR / "jobs.jsonl"

    if candidates_path.exists():
        for line in candidates_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            docs.append(f"{row.get('resume_text', '')} {' '.join(row.get('raw_skills', []))}".strip())

    if jobs_path.exists():
        for line in jobs_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            skills = " ".join([*row.get("required_skills", []), *row.get("preferred_skills", [])])
            docs.append(f"{row.get('title', '')} {skills}".strip())

    if not docs:
        docs = [f"{canon} {' '.join(aliases)}" for canon, aliases in normalizer.taxonomy.items()]
    return docs


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load taxonomy normalizer and pre-fitted HybridMatcher once on startup."""
    normalizer = get_default_normalizer()
    matcher = HybridMatcher()
    matcher.fit(_load_startup_corpus(normalizer))
    app.state.normalizer = normalizer
    app.state.matcher = matcher
    try:
        yield
    finally:
        app.state.normalizer = None
        app.state.matcher = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="Resume Matcher AI API",
        version="1.0.0",
        description="Explainable CPU-only resume-to-job matching microservice.",
        lifespan=lifespan,
    )

    @app.get("/healthz", response_model=HealthResponse, tags=["Health"])
    async def healthz(request: Request) -> HealthResponse:
        matcher: HybridMatcher = request.app.state.matcher
        return HealthResponse(status="ok", model_version=matcher.model_version)

    @app.post("/api/v1/match", response_model=MatchResponse, tags=["Matching"])
    async def match_resume(payload: MatchRequest, request: Request) -> MatchResponse:
        t0 = time.perf_counter()
        matcher: HybridMatcher = request.app.state.matcher

        candidate = {
            "candidate_id": "api_candidate",
            "years_exp": payload.candidate_years_exp,
            "raw_skills": payload.candidate_skills,
            "resume_text": payload.candidate_resume,
        }
        job = {
            "job_id": "api_job",
            "title": payload.job_title,
            "description": payload.job_description,
            "min_exp": payload.job_min_exp,
            "required_skills": payload.required_skills,
            "preferred_skills": payload.preferred_skills,
        }

        result = matcher.score_pair(candidate, job)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        request_id = f"req_{uuid.uuid4().hex[:6]}"

        return MatchResponse(
            score=result["score"],
            matched_required=result["matched_required"],
            missing_required=result["missing_required"],
            matched_preferred=result["matched_preferred"],
            score_breakdown=ScoreBreakdown(**result["score_breakdown"]),
            cap_applied=result["cap_applied"],
            model_version=result["model_version"],
            upskilling_tip=result["upskilling_tip"],
            latency_ms=latency_ms,
            request_id=request_id,
        )

    return app


app = create_app()
