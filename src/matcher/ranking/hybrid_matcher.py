"""Config-driven CPU hybrid resume-to-job matcher and baseline keyword scorer."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.safety.guardrails import redact_pii, sanitize_prompt_injection
from matcher.taxonomy import extract_skills

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "matcher_weights.json"
_REQUIRED_WEIGHT_KEYS = ("mandatory", "preferred", "semantic", "experience")
_PROXY_FIELD_RE = re.compile(
    r"\b(?:name|candidate\s+name|city|location|address|gender|age|university)\s*:\s*[^,.;\n]+",
    re.IGNORECASE,
)
_PROXY_CITY_RE = re.compile(
    r"\b(?:lahore|karachi|islamabad|rawalpindi|faisalabad|multan|peshawar|quetta|sialkot|hyderabad|gujranwala)\b",
    re.IGNORECASE,
)
_SAFETY_TOKEN_RE = re.compile(
    r"\[(?:REDACTED_CNIC|REDACTED_PHONE|REDACTED_EMAIL|STRIPPED_INJECTION)\]"
)


def _clean_text_for_scoring(text: str) -> str:
    """Strip PII, prompt injections, demographic proxies, and extra whitespace."""
    if not text:
        return ""
    redacted, _ = redact_pii(text)
    sanitized, _ = sanitize_prompt_injection(redacted)
    stripped = _SAFETY_TOKEN_RE.sub(" ", sanitized)
    stripped = _PROXY_FIELD_RE.sub(" ", stripped)
    stripped = _PROXY_CITY_RE.sub(" ", stripped)
    return " ".join(stripped.split())


def load_matcher_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate scoring weights and guardrails from JSON config."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    weights = cfg.get("weights", {})
    missing = [k for k in _REQUIRED_WEIGHT_KEYS if k not in weights]
    if missing:
        raise ValueError(f"Missing required weight keys in {path}: {missing}")
    if any(float(weights[k]) < 0.0 for k in _REQUIRED_WEIGHT_KEYS):
        raise ValueError(f"Weights must be non-negative in {path}.")
    total = sum(float(weights[k]) for k in _REQUIRED_WEIGHT_KEYS)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Weights in {path} must sum to 1.0 (got {total}).")
    return cfg


def _normalize_skills(raw_skills: Sequence[str], extra_text: str = "") -> set[str]:
    """Normalize explicit skill lists and free text into canonical skill IDs."""
    canonical: set[str] = set()
    for item in raw_skills:
        cleaned = str(item).strip()
        if not cleaned:
            continue
        extracted = extract_skills(cleaned)["canonical_skills"]
        if extracted:
            canonical.update(extracted)
        else:
            canonical.add(cleaned.lower())

    if extra_text and extra_text.strip():
        canonical.update(extract_skills(extra_text)["canonical_skills"])
    return canonical


def _build_upskilling_tip(missing_required: list[str]) -> str:
    if not missing_required:
        return (
            "All required skills matched; highlight measurable project outcomes "
            "and preferred skills to stand out further."
        )
    if len(missing_required) == 1:
        skill = missing_required[0]
        return (
            f"Add a hands-on project demonstrating {skill} to cover your only "
            "missing required skill and lift your match score."
        )
    top_missing = ", ".join(missing_required[:3])
    return (
        f"Prioritize building practical experience in {top_missing} "
        f"to close {len(missing_required)} missing required skills."
    )


class HybridMatcher:
    """Explainable two-signal (taxonomy + TF-IDF cosine + experience) CPU matcher."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.config = config if config is not None else load_matcher_config(config_path)
        self.model_version = str(self.config.get("model_version", "hybrid-v1.0"))
        self.weights = {k: float(v) for k, v in self.config["weights"].items()}
        self.guardrails = self.config["guardrails"]
        self.experience_cfg = self.config["experience"]
        self.tfidf_cfg = self.config["tfidf"]
        self._vectorizer: TfidfVectorizer | None = None

    def _new_vectorizer(self) -> TfidfVectorizer:
        ngram = tuple(self.tfidf_cfg.get("ngram_range", (1, 2)))
        return TfidfVectorizer(
            sublinear_tf=bool(self.tfidf_cfg.get("sublinear_tf", True)),
            ngram_range=(int(ngram[0]), int(ngram[1])),
            min_df=int(self.tfidf_cfg.get("min_df", 1)),
            stop_words=self.tfidf_cfg.get("stop_words", "english"),
        )

    def fit(self, documents: Sequence[str]) -> HybridMatcher:
        """Optionally pre-fit TF-IDF vocabulary and IDF weights across a corpus."""
        non_empty = [doc.strip() for doc in documents if doc and doc.strip()]
        if not non_empty:
            self._vectorizer = None
            return self
        vec = self._new_vectorizer()
        try:
            vec.fit(non_empty)
            self._vectorizer = vec
        except ValueError:
            self._vectorizer = None
        return self

    def _compute_text_similarity(self, cand_text: str, job_text: str) -> float:
        if not cand_text.strip() or not job_text.strip():
            return 0.0
        try:
            if self._vectorizer is not None:
                matrix = self._vectorizer.transform([cand_text, job_text])
            else:
                matrix = self._new_vectorizer().fit_transform([cand_text, job_text])
            sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
            return min(max(sim, 0.0), 1.0)
        except ValueError:
            return 0.0

    def _compute_experience_alignment(self, years_exp: float, min_exp: float) -> float:
        years = max(0.0, float(years_exp))
        required = max(0.0, float(min_exp))
        if required <= 0.0 or years >= required:
            return 1.0
        fresh_max = float(self.experience_cfg["fresh_grad_max_exp"])
        if years == 0.0 and required <= fresh_max:
            return float(self.experience_cfg["fresh_grad_baseline"])
        floor = float(self.experience_cfg["under_min_floor"])
        return max(floor, min(1.0, years / required))

    @staticmethod
    def build_candidate_text(candidate: dict[str, Any], canonical_skills: set[str]) -> str:
        clean_resume = _clean_text_for_scoring(str(candidate.get("resume_text", "")))
        sorted_skills = " ".join(sorted(canonical_skills))
        parts = [clean_resume, sorted_skills]
        return " ".join(p for p in parts if p).strip()

    @staticmethod
    def build_job_text(
        job: dict[str, Any],
        req_skills: set[str],
        pref_skills: set[str],
    ) -> str:
        parts = [
            str(job.get("title", "")).strip(),
            str(job.get("description", "")).strip(),
            " ".join(sorted(req_skills)),
            " ".join(sorted(pref_skills)),
        ]
        return " ".join(p for p in parts if p).strip()

    def score_pair(self, candidate: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        """Compute bounded 0-100 hybrid score and full explanation for a pair."""
        clean_resume = _clean_text_for_scoring(str(candidate.get("resume_text", "")))
        req_skills = _normalize_skills(job.get("required_skills", []))
        pref_skills = _normalize_skills(job.get("preferred_skills", [])) - req_skills
        cand_skills = _normalize_skills(
            candidate.get("raw_skills", []),
            clean_resume,
        )

        matched_required = sorted(cand_skills & req_skills)
        missing_required = sorted(req_skills - cand_skills)
        matched_preferred = sorted(cand_skills & pref_skills)

        mandatory_cov = len(matched_required) / len(req_skills) if req_skills else 1.0
        preferred_cov = len(matched_preferred) / len(pref_skills) if pref_skills else 1.0

        cand_text = self.build_candidate_text(candidate, cand_skills)
        job_text = self.build_job_text(job, req_skills, pref_skills)
        deterministic_only = (
            os.environ.get("MATCHER_MODE", "hybrid").strip().lower() == "deterministic_only"
        )
        text_sim = 0.0 if deterministic_only else self._compute_text_similarity(cand_text, job_text)

        # Zero-signal resumes (e.g., emoji-only or stripped noise) must score 0.0
        # rather than receiving free preferred/experience points.
        if not cand_skills and text_sim == 0.0:
            return {
                "candidate_id": candidate.get("candidate_id"),
                "job_id": job.get("job_id"),
                "score": 0.0,
                "matched_required": [],
                "missing_required": sorted(req_skills),
                "matched_preferred": [],
                "score_breakdown": {
                    "mandatory": 0.0,
                    "preferred": 0.0,
                    "semantic": 0.0,
                    "experience": 0.0,
                },
                "cap_applied": bool(req_skills),
                "model_version": self.model_version,
                "upskilling_tip": _build_upskilling_tip(sorted(req_skills)),
            }

        exp_align = self._compute_experience_alignment(
            float(candidate.get("years_exp", 0.0)),
            float(job.get("min_exp", 0.0)),
        )

        breakdown = {
            "mandatory": round(self.weights["mandatory"] * mandatory_cov * 100.0, 2),
            "preferred": round(self.weights["preferred"] * preferred_cov * 100.0, 2),
            "semantic": round(self.weights["semantic"] * text_sim * 100.0, 2),
            "experience": round(self.weights["experience"] * exp_align * 100.0, 2),
        }

        raw_score = (
            self.weights["mandatory"] * mandatory_cov
            + self.weights["preferred"] * preferred_cov
            + self.weights["semantic"] * text_sim
            + self.weights["experience"] * exp_align
        ) * 100.0

        threshold = float(self.guardrails["mandatory_coverage_threshold"])
        max_cap = float(self.guardrails["max_capped_score"])
        cap_applied = mandatory_cov < threshold
        final_score = min(raw_score, max_cap) if cap_applied else raw_score
        final_score = round(min(max(final_score, 0.0), 100.0), 2)

        return {
            "candidate_id": candidate.get("candidate_id"),
            "job_id": job.get("job_id"),
            "score": final_score,
            "matched_required": matched_required,
            "missing_required": missing_required,
            "matched_preferred": matched_preferred,
            "score_breakdown": breakdown,
            "cap_applied": cap_applied,
            "model_version": self.model_version,
            "upskilling_tip": _build_upskilling_tip(missing_required),
        }

    def rank_candidates(
        self,
        job: dict[str, Any],
        candidates: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Score and deterministically rank candidates for a job posting."""
        scored = [self.score_pair(cand, job) for cand in candidates]
        scored.sort(
            key=lambda r: (
                -r["score"],
                -len(r["matched_required"]),
                str(r.get("candidate_id") or ""),
            )
        )
        return scored


def _raw_tokens(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if tok}


def baseline_keyword_score(candidate: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    """Naive exact-token overlap baseline without taxonomy aliases, TF-IDF, or cap."""
    cand_tokens = _raw_tokens(
        " ".join(str(s) for s in candidate.get("raw_skills", []))
        + " "
        + str(candidate.get("resume_text", ""))
    )
    job_tokens = _raw_tokens(
        str(job.get("title", ""))
        + " "
        + " ".join(str(s) for s in job.get("required_skills", []))
        + " "
        + " ".join(str(s) for s in job.get("preferred_skills", []))
    )
    if not job_tokens:
        overlap = 0.0
    else:
        overlap = len(cand_tokens & job_tokens) / len(job_tokens)

    return {
        "candidate_id": candidate.get("candidate_id"),
        "job_id": job.get("job_id"),
        "score": round(min(max(overlap * 100.0, 0.0), 100.0), 2),
        "model_version": "baseline-keyword-v0.1",
    }
