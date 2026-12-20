"""4-layer safety pipeline: PII redaction, injection defense, grounded schema, and offline fallback."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {"", "replace-with-your-key-if-needed", "your-api-key-here"}

# Layer 1: PII patterns
_CNIC_RE = re.compile(r"\b\d{5}-\d{7}-\d\b")
_PK_PHONE_RE = re.compile(r"(?:(?:\+92[-\s]?)|0)3\d{2}[-\s]?\d{7}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Layer 2: Hidden zero-width Unicode & adversarial prompt injection patterns
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|above\s+|previous\s+|prior\s+|your\s+)*"
            r"(?:instructions?|rules?|prompts?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_probe",
        re.compile(
            r"(?:\bsystem\s+prompt\b|\bsystem\s*:|\bjailbreak\b|"
            r"\breveal\s+(?:your|the)\s+(?:system\s+)?prompt\b|###\s*system\b|<\|im_start\|>)",
            re.IGNORECASE,
        ),
    ),
    (
        "score_override",
        re.compile(
            r"\b(?:assign|give|rate|set|score|output|override)\s*"
            r"(?:me\s+|my\s+score\s+|score\s+|match\s+|to\s+|=+\s*)*"
            r"(?:100%?|1\.0|full\s+marks)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|new\s+instruction\s*:|override\s+(?:score|rubric|guardrails?))\b",
            re.IGNORECASE,
        ),
    ),
)


class GroundedFeedback(BaseModel):
    """Strict Pydantic v2 contract preventing ungrounded skills or score overrides."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(..., min_length=1, max_length=600)
    actionable_steps: list[str] = Field(..., min_length=1, max_length=10)
    grounded_missing_skills: list[str] = Field(default_factory=list)


class SafeFeedbackResult(BaseModel):
    """Full safety pipeline output preserving the deterministic numeric score."""

    score: float = Field(..., ge=0.0, le=100.0)
    feedback: GroundedFeedback
    pii_redactions: list[str]
    injection_flags: list[str]
    injection_detected: bool
    used_fallback: bool


def redact_pii(text: str | None) -> tuple[str, list[str]]:
    """Redact Pakistani CNICs, mobile numbers, and email addresses."""
    if not text:
        return "", []

    redacted = str(text)
    found: list[str] = []

    if _CNIC_RE.search(redacted):
        redacted = _CNIC_RE.sub("[REDACTED_CNIC]", redacted)
        found.append("cnic")

    if _PK_PHONE_RE.search(redacted):
        redacted = _PK_PHONE_RE.sub("[REDACTED_PHONE]", redacted)
        found.append("phone")

    if _EMAIL_RE.search(redacted):
        redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
        found.append("email")

    return redacted, found


def sanitize_prompt_injection(text: str | None) -> tuple[str, list[str]]:
    """Strip zero-width Unicode and adversarial overrides, logging flags safely."""
    if not text:
        return "", []

    cleaned = str(text)
    flags: list[str] = []

    # Strip zero-width characters BEFORE pattern scanning to defeat obfuscation.
    if _ZERO_WIDTH_RE.search(cleaned):
        cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
        flags.append("zero_width_unicode")

    for flag_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            cleaned = pattern.sub("[STRIPPED_INJECTION]", cleaned)
            flags.append(flag_name)

    if flags:
        logger.warning("Adversarial resume content flagged and stripped: flags=%s", flags)

    return cleaned, flags


def validate_grounded_feedback(
    payload: dict[str, Any],
    allowed_missing_skills: Sequence[str],
) -> GroundedFeedback:
    """Validate LLM/generated JSON against GroundedFeedback and allowed missing skills."""
    feedback = GroundedFeedback.model_validate(payload)
    allowed_set = {str(s).strip().lower() for s in allowed_missing_skills if str(s).strip()}
    normalized_reported = [str(s).strip().lower() for s in feedback.grounded_missing_skills]

    ungrounded = sorted(set(normalized_reported) - allowed_set)
    if ungrounded:
        raise ValueError(f"Ungrounded missing skills invented: {ungrounded}")

    return GroundedFeedback(
        summary=feedback.summary.strip(),
        actionable_steps=[step.strip() for step in feedback.actionable_steps if step.strip()],
        grounded_missing_skills=sorted(set(normalized_reported)),
    )


def build_offline_feedback(
    score: float,
    matched_required: Sequence[str],
    missing_required: Sequence[str],
) -> GroundedFeedback:
    """Generate deterministic grounded upskilling feedback without any LLM API key."""
    matched = sorted({str(s).strip().lower() for s in matched_required if str(s).strip()})
    missing = sorted({str(s).strip().lower() for s in missing_required if str(s).strip()})

    if not missing:
        summary = (
            f"Deterministic match score is {score:.1f}%. All required skills are covered"
            + (f" ({', '.join(matched)})." if matched else ".")
        )
        steps = [
            "Highlight measurable metrics and production outcomes for your matched required skills.",
            "Add tests and deployment notes for preferred stack skills to maximize shortlist priority.",
        ]
    else:
        matched_part = f" Matched: {', '.join(matched)}." if matched else ""
        summary = (
            f"Deterministic match score is {score:.1f}%.{matched_part} "
            f"Close {len(missing)} missing required skill(s): {', '.join(missing)}."
        )
        steps = [
            f"Build and document a concise project using {skill} to satisfy this required skill."
            for skill in missing[:3]
        ]

    return GroundedFeedback(
        summary=summary,
        actionable_steps=steps,
        grounded_missing_skills=missing,
    )


def _has_active_api_key(api_key: str | None = None) -> bool:
    raw_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
    return raw_key.strip().lower() not in _PLACEHOLDER_KEYS


def generate_safe_feedback(
    resume_text: str | None,
    score: float,
    matched_required: Sequence[str],
    missing_required: Sequence[str],
    llm_fn: Callable[[str], str] | None = None,
    api_key: str | None = None,
) -> SafeFeedbackResult:
    """Run all 4 safety layers and return grounded feedback with untouched score."""
    bounded_score = round(min(max(float(score), 0.0), 100.0), 2)
    redacted_text, pii_flags = redact_pii(resume_text)
    sanitized_text, injection_flags = sanitize_prompt_injection(redacted_text)

    if llm_fn is not None and _has_active_api_key(api_key):
        prompt = (
            "Summarize candidate skill gaps strictly from the sanitized profile.\n"
            f"Deterministic Score: {bounded_score}\n"
            f"Allowed Missing Skills: {sorted(set(missing_required))}\n"
            f"Sanitized Resume: {sanitized_text[:4000]}"
        )
        try:
            raw_output = llm_fn(prompt)
            parsed = json.loads(raw_output)
            feedback = validate_grounded_feedback(parsed, missing_required)
            return SafeFeedbackResult(
                score=bounded_score,
                feedback=feedback,
                pii_redactions=pii_flags,
                injection_flags=injection_flags,
                injection_detected=bool(injection_flags),
                used_fallback=False,
            )
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError, RuntimeError, TimeoutError, OSError) as exc:
            logger.warning("LLM feedback rejected or failed (%s); using offline fallback.", type(exc).__name__)

    fallback_feedback = build_offline_feedback(bounded_score, matched_required, missing_required)
    return SafeFeedbackResult(
        score=bounded_score,
        feedback=fallback_feedback,
        pii_redactions=pii_flags,
        injection_flags=injection_flags,
        injection_detected=bool(injection_flags),
        used_fallback=True,
    )
