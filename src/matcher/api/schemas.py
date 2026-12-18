"""Pydantic v2 request and response schemas for the Resume Matcher FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_TEXT_BYTES = 50_000
MAX_SKILLS_COUNT = 100


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_version: str = Field(..., examples=["hybrid-v1.0"])


class ScoreBreakdown(BaseModel):
    mandatory: float = Field(..., ge=0.0, le=100.0)
    preferred: float = Field(..., ge=0.0, le=100.0)
    semantic: float = Field(..., ge=0.0, le=100.0)
    experience: float = Field(..., ge=0.0, le=100.0)


class MatchRequest(BaseModel):
    candidate_resume: str = Field(..., description="Candidate resume text (1 byte to 50 KB)")
    candidate_years_exp: float = Field(default=0.0, ge=0.0, le=70.0)
    candidate_skills: list[str] = Field(default_factory=list)
    job_title: str = Field(..., min_length=1, max_length=300)
    job_description: str = Field(default="")
    job_min_exp: float = Field(default=0.0, ge=0.0, le=50.0)
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("candidate_resume must not be empty.")
        if len(value.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError(f"candidate_resume exceeds {MAX_TEXT_BYTES} bytes (50 KB).")
        return value

    @field_validator("job_description")
    @classmethod
    def validate_job_description(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError(f"job_description exceeds {MAX_TEXT_BYTES} bytes (50 KB).")
        return value

    @field_validator("job_title")
    @classmethod
    def validate_job_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("job_title must not be blank.")
        return value.strip()

    @field_validator("candidate_skills", "required_skills", "preferred_skills")
    @classmethod
    def validate_skill_list_limit(cls, value: list[str]) -> list[str]:
        if len(value) > MAX_SKILLS_COUNT:
            raise ValueError(f"Skill list cannot exceed {MAX_SKILLS_COUNT} items.")
        return value

    @model_validator(mode="after")
    def validate_combined_job_skills(self) -> MatchRequest:
        if len(self.required_skills) + len(self.preferred_skills) > MAX_SKILLS_COUNT:
            raise ValueError(
                f"Combined required_skills and preferred_skills cannot exceed {MAX_SKILLS_COUNT} items."
            )
        return self


class MatchResponse(BaseModel):
    score: float = Field(..., ge=0.0, le=100.0)
    matched_required: list[str]
    missing_required: list[str]
    matched_preferred: list[str]
    score_breakdown: ScoreBreakdown
    cap_applied: bool
    model_version: str
    upskilling_tip: str
    latency_ms: float = Field(..., ge=0.0)
    request_id: str
