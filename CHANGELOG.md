# Changelog

All notable changes to **Resume Matcher AI** are documented in this file.

## [1.0.0] - 2026-12-19

### Added
- **Deterministic Data & Evaluation (`Week 1–2`):**
  - `src/matcher/data_gen.py` generating byte-identical `seed=42` synthetic cohorts (300 candidates, 60 jobs, 1,200 outcomes over 6 months) with realistic messiness and sparse fresh-grad profiles.
  - Frozen `data/eval/golden_eval_v1.0.jsonl` (120 graded pairs across AI/ML, Backend, Frontend, Data) locked with `golden_eval_v1.0.sha256`.
  - Architecture & evaluation specs in `docs/` (`rfc-001-matching-pipeline.md`, `golden-eval-spec.md`, `cost-latency-brief.md`, `red-team-resolution-log.md`).
- **Canonical Skill Taxonomy (`Week 2`):**
  - `data/taxonomy.json` with 69 canonical skills and 174 aliases across ML, Data, Backend, Frontend, and DevOps.
  - `src/matcher/taxonomy/normalizer.py` (`extract_skills`) using lookaround boundaries and longest-match span tracking to handle `C++`, `C#`, `.NET`, and `Node.js` while blocking `"Go"` inside `"Google"` and `"R"` inside `"React"`.
- **Config-Driven Hybrid Ranker & FastAPI Microservice (`Week 3`):**
  - `config/matcher_weights.json` and `src/matcher/ranking/hybrid_matcher.py` (`HybridMatcher`) combining canonical coverage, `TfidfVectorizer(sublinear_tf=True)` cosine similarity, experience alignment, and the `55.0` mandatory-skill guardrail cap (`Precision@5 = 0.8500`, `NDCG@10 = 0.9358`).
  - `src/matcher/api/app.py` and `schemas.py` exposing `GET /healthz`, `POST /api/v1/match`, and Swagger `/docs` with FastAPI `lifespan` startup caching (`5.59 ms` p95) and strict Pydantic v2 validation (`422` on `> 50 KB` text or `> 100` skills).
- **Fairness, 4-Layer Guardrails & Release Governance (`Week 4–6`):**
  - `src/matcher/safety/fairness.py` implementing Four-Fifths (80%) adverse impact verification (`impact_ratio = 0.945` on synthetic cohort).
  - `src/matcher/safety/guardrails.py` implementing CNIC/phone/email PII redaction, zero-width Unicode and prompt-injection stripping, strict `GroundedFeedback` schema validation, `TimeoutError` handling, and 100% offline deterministic fallback.
  - `tests/test_eval_gate.py`, `tests/test_behavioral.py`, `tests/test_safety.py`, and `tests/test_api.py` (82/82 passing pytest tests).
  - `MODEL_CARD.md`, `RUNBOOK.md`, and `MATCHER_MODE=deterministic_only` emergency rollback flag.
