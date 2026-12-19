# Model Card — Resume Matcher AI (`hybrid-v1.0`)

## 1. Model Details & Provenance
- **Model Name / Version:** `hybrid-v1.0` (`HybridMatcher`)
- **Architecture Summary:**
  - **Skill Normalization:** Deterministic boundary-safe regex taxonomy (`data/taxonomy.json`, 69 canonical skills, 174 aliases) protecting punctuation tokens (`C++`, `C#`, `.NET`, `Node.js`) and blocking substring false positives (`Go` vs. `Google`, `R` vs. `React`).
  - **Hybrid Scoring Formula (`config/matcher_weights.json`):** `0.55` mandatory skill coverage + `0.20` preferred skill coverage + `0.15` `TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))` cosine similarity + `0.10` experience alignment, scaled `0–100`.
  - **Mandatory Guardrail Cap:** Scores are capped at `55.0` whenever `mandatory_skill_coverage < 0.50`.
  - **4-Layer Safety Pipeline (`src/matcher/safety/guardrails.py`):** Redacts Pakistani CNICs, mobile numbers, and emails; strips zero-width Unicode and prompt injections; validates grounded outputs with Pydantic v2; and falls back offline deterministically when no LLM API key is active.
- **Training & Evaluation Data Provenance:** **100% synthetic** (`seed=42`, generated on CPU via `src/matcher/data_gen.py` and frozen `data/eval/golden_eval_v1.0.jsonl`). Zero real candidate resumes or private PII are included.

## 2. Intended Use & Out-of-Scope Uses
- **Intended Use:** **Human-in-the-loop decision-support tool** that helps recruiters prioritize large applicant pools, surface matched vs. missing required skills transparently, and provide candidates with grounded upskilling tips.
- **Out-of-Scope Uses (Prohibited):**
  - **This system is a human-in-the-loop decision-support tool and must NEVER auto-reject candidates or make autonomous hiring decisions without human recruiter review.**
  - Must not be used to infer protected attributes (gender, ethnicity, socioeconomic status, age, or city stereotypes) or evaluate non-technical/executive roles outside the skill taxonomy.

## 3. Offline Performance & Fairness Summary

| Evaluation Suite / Metric | Measured Result | Gate / Baseline | Notes |
|---|---:|---:|---|
| **Golden Eval `NDCG@10`** (`N=120` pairs) | **0.9358** | `>= 0.80` (Baseline: `0.9017`) | `+0.0341` lift over keyword overlap |
| **Golden Eval `Precision@5`** (`N=120` pairs) | **0.8500** | `>= 0.75` (Baseline: `0.8000`) | `+0.0500` lift over keyword overlap |
| **Golden Eval `MRR` / `Hard-Neg FP Rate`** | **1.0000 / 0.0000** | `MRR >= 0.85` / `FP <= 0.10` | Zero Label 0 hard negatives scored `>= 60` |
| **Fresh-Grad Slice `NDCG@10`** | **0.9831** | `>= 0.80` | Tested on concise `<= 1` yr profiles |
| **FastAPI Latency (`N=100`, CPU)** | **4.34 ms p50 / 5.59 ms p95** | `< 25 ms` Stage-2 target | `5.70 ms` p99 (`TestClient` round-trip) |
| **Four-Fifths Fairness Audit** (`N=300` cohort) | **`impact_ratio = 0.945`** | `>= 0.80` | `North: 0.217`, `South_Central: 0.205`, `passes_four_fifths = True` |

### Known Failure Modes & Limitations
- **Sparse Fresh-Grad Profiles:** Extremely short CVs (`< 15` words) or missing project descriptions reduce TF-IDF cosine signal (relying primarily on canonical skill tags).
- **Niche / Unlisted Skills:** Frameworks absent from `data/taxonomy.json` fall back to cleaned literal tokens and miss synonym linking until added to the taxonomy.
- **Unverified Self-Reported Claims:** Static keyword/TF-IDF matching cannot verify depth of production experience; human technical interviews remain mandatory.

## 4. Production Drift & SLO Alerts
1. **`unknown_skill_rate > 15%`** (24h rolling window): Signals emerging frameworks or resume aliases not yet mapped in `data/taxonomy.json` — trigger taxonomy review PR.
2. **`score_distribution PSI > 0.20`** (Population Stability Index vs. validation baseline): Signals candidate pool shift, score inflation, or silent normalization regression — page ML on-call and audit score histograms.
3. **`p95_latency > 200ms`** or **`http_5xx_rate > 1%`** (5-minute window): Signals CPU contention, oversized input anomalies, or upstream LLM timeout leakage — execute the 30-second rollback runbook (`RUNBOOK.md`).
