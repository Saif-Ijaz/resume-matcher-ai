"""Fairness and prompt guardrails module (Week 4)."""

from matcher.safety.guardrails import (
    GroundedFeedback,
    SafeFeedbackResult,
    build_offline_feedback,
    generate_safe_feedback,
    redact_pii,
    sanitize_prompt_injection,
    validate_grounded_feedback,
)

__all__ = [
    "GroundedFeedback",
    "SafeFeedbackResult",
    "build_offline_feedback",
    "generate_safe_feedback",
    "redact_pii",
    "sanitize_prompt_injection",
    "validate_grounded_feedback",
]
