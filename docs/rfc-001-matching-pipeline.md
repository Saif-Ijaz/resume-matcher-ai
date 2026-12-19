# RFC-001: Explainable Resume-to-Job Matching Pipeline & Skill Taxonomy

- **Status:** Proposed (Week 1 — Milestone 2)
- **System:** Smart Resume-to-Job Matching Assistant (`resume-matcher-ai`)
- **Scale Target:** 50,000 candidates × 5,000 active jobs (CPU-only, zero paid API keys)
- **End-to-End Latency Target:** < 150 ms p95 per match request

---

## 1. Two-Stage Architecture Flow

A single brute-force pass scoring a candidate against all 5,000 active jobs with rich text and explanation generation is too slow and noisy. Instead, we use a **two-stage retrieve-and-rerank pipeline**:

```text
Candidate Profile / Resume
        │
        ▼
[0. Skill Normalization & PII Scrubbing]  (< 5 ms)
   • Canonicalize raw_skills via Taxonomy
   • Strip proxy/PII tokens before scoring
        │
        ▼
[1. Stage 1: Fast Recall — Top-100 Jobs]   (< 25 ms p95)
   • Inverted Index on canonical required_skills
   • + Lightweight CPU vector / TF-IDF cosine search over 5,000 job docs
   • Union/merge top-100 active jobs
        │
        ▼
[2. Stage 2: Explainable Re-Ranker]       (< 125 ms p95)
   • Score top-100 jobs on 0–100 scale
   • Compute matched_required, missing_required, score_breakdown
   • Generate deterministic upskilling_tip
        │
        ▼
FastAPI JSON Response (Total < 150 ms)
```

### Stage 1 — Fast Recall (< 25 ms)
- **Goal:** Narrow 5,000 active jobs down to the **top-100** plausible matches with high recall so good matches are never dropped early.
- **How it works:**
  1. **Canonical Skill Inverted Index:** Maps each canonical skill (e.g., `python`, `fastapi`, `postgresql`) to the posting IDs of active jobs. Looking up a candidate's normalized skills intersects/scores posting lists in **< 2 ms** in RAM.
  2. **Lightweight Vector / Lexical Index:** Pre-computes normalized vectors for all 5,000 jobs in memory (e.g., 5,000 × 384 float32 ≈ **7.7 MB**, or sparse TF-IDF matrix < 5 MB). A single dot-product against 5,000 rows takes **< 15 ms** on a standard laptop CPU.
  3. **Candidate Pool Merge:** Combine inverted-index hits and vector top-K hits, keeping the top-100 unique `job_id`s (filtering out closed/expired jobs).

### Stage 2 — Explainable Re-Ranker (< 125 ms)
- **Goal:** Score only the **100 retrieved jobs** accurately on a **0–100** scale and produce human-readable explanations.
- **How it works:**
  1. Compute structured sub-scores per `(candidate, job)` pair:
     - **Required skill match** (exact canonical set intersection against `required_skills`)
     - **Preferred skill bonus** (intersection against `preferred_skills`)
     - **Resume-to-job text relevance** (calibrated ML / TF-IDF + embedding similarity)
     - **Experience alignment** (soft sigmoid/clipped fit around `min_exp`, avoiding harsh cliffs for fresh grads with `0` years)
  2. Apply a **missing-required guard**: if a candidate is missing > 50% of `required_skills`, cap the final score (e.g., max 65) so nice-to-have fluff never inflates a bad core fit.
  3. Generate `matched_required`, `missing_required`, `score_breakdown`, and a deterministic `upskilling_tip` pointing to the highest-impact missing required skill.

---

## 2. Canonical Skill Taxonomy Design

Raw resumes and job descriptions contain inconsistent casing, trailing whitespace, punctuation variants, and aliases. Every skill passes through a deterministic normalizer (`trim -> lowercase -> separator cleanup -> alias lookup`) before indexing or scoring.

### Concrete Alias Mappings (12 Examples)

| Raw Variants (Messy Input) | Canonical Skill ID | Category |
|---|---|---|
| `Vue3`, `Vue.js`, `VueJS`, `vue 3` | `vue` | Frontend |
| `scikit-learn`, `sklearn`, `Scikit-Learn`, `SKLearn ` | `scikit-learn` | ML / Data |
| `Postgres`, `PostgreSQL`, `PSQL`, `postgresql` | `postgresql` | Database |
| `Node.js`, `NodeJS`, `nodejs`, `Node JS` | `nodejs` | Backend |
| `Python`, `python `, `PYTHON`, `Python3` | `python` | Language |
| `React`, `React.js`, `ReactJS`, `reactjs` | `react` | Frontend |
| `FastAPI`, `fast api`, `Fast API ` | `fastapi` | Backend |
| `Kubernetes`, `k8s`, `K8S` | `kubernetes` | DevOps / Cloud |
| `TypeScript`, `TS`, `type script` | `typescript` | Language |
| `TensorFlow`, `TF`, `Tensor Flow` | `tensorflow` | ML / Deep Learning |
| `AWS`, `Amazon Web Services`, `aws ` | `aws` | Cloud |
| `NLP`, `Natural Language Processing`, `nlp ` | `nlp` | ML / AI |

*Unknown/unmapped tokens* (e.g., niche internal tools) are cleaned (`strip().lower()`), preserved safely as pass-through tokens without crashing, and logged for taxonomy expansion.

### Separating Mandatory vs. Nice-to-Have Skills
Jobs explicitly store `required_skills` (mandatory) and `preferred_skills` (nice-to-have), and our scoring formula treats them asymmetrically:

- **Mandatory (`required_skills`) — 60% base weight + eligibility gate:**
  - Directly drives core fit (`matched_required / len(required_skills)`).
  - Any unmet required skill populates `missing_required` and triggers a score cap if core coverage is below threshold.
  - Edge case: if a job has an empty `required_skills` list, coverage defaults to `1.0` with a warning flag rather than dividing by zero.
- **Nice-to-Have (`preferred_skills`) — 20% bonus weight:**
  - Acts purely as an upside differentiator among candidates who satisfy core requirements; missing a preferred skill **never** penalizes the candidate below baseline or triggers a missing-requirement warning.
- **Remaining 20% weight:** 15% semantic/lexical resume-job alignment + 5% experience alignment.

---

## 3. Explainable API JSON Contract (`POST /v1/match`)

Every response from the Week 3 FastAPI service exposes exact match drivers, missing gaps, versioning, and actionable feedback—never a bare number.

### Example Response (`200 OK`)

```json
{
  "candidate_id": "cand_0042",
  "job_id": "job_0007",
  "score": 74.5,
  "matched_required": [
    "python",
    "fastapi",
    "postgresql"
  ],
  "missing_required": [
    "docker"
  ],
  "matched_preferred": [
    "scikit-learn",
    "git"
  ],
  "score_breakdown": {
    "required_skills_score": 45.0,
    "preferred_skills_score": 13.3,
    "semantic_similarity_score": 11.7,
    "experience_fit_score": 4.5
  },
  "model_version": "hybrid-ranker-v1.0.0",
  "upskilling_tip": "Adding Docker (containerizing your FastAPI service with a Dockerfile) covers your only missing required skill and could raise your match score into the 88-92 range.",
  "fallback_used": false,
  "latency_ms": 38.4
}
```

### Contract Guarantees & Validation
- `score` is strictly bounded to `[0.0, 100.0]` and equals the sum of `score_breakdown` components (subject to rounding).
- Invalid payloads (e.g., negative `years_exp`, empty `candidate_id`) fail fast with HTTP `422 Unprocessable Entity` via Pydantic schema validation; unknown IDs return HTTP `404 Not Found`.

---

## 4. Anti-Leakage Split, Fairness & Fallback Policy

### Chronological Data Split (Anti-Leakage)
Historical application outcomes span 6 months and **must** be split chronologically rather than randomly:
- **Train:** Months 1–4 (e.g., Jan–Apr, or `2026-06`–`2026-09` in synthetic data)
- **Validation:** Month 5 (e.g., May)
- **Test:** Month 6 (e.g., Jun)

**Why not random splitting?**
1. **Prevents future data leakage:** Random splits allow the model to train on Month 6 hiring trends, new job templates, or shifted shortlisting bar rates and "predict" Month 2 outcomes.
2. **Prevents candidate/job temporal leakage:** A candidate applying multiple times across months would have future outcomes leak into training representations of past applications.
3. **Matches production reality:** In production, models trained on historical decisions must generalize forward to unseen future months and new job postings.

### Fairness & Excluded Proxy Features
To prevent demographic and socioeconomic bias, the ranking model **never** receives or trains on sensitive or proxy attributes:
- **Explicitly excluded features:**
  - `city` / neighborhood stereotypes (e.g., penalizing applicants from smaller cities vs. major metros)
  - `gender` (or gendered pronouns/names)
  - `age` / birth year / graduation year proxies
  - `university_name` / college tier prestige
- **Text scrubbing & auditing:** Before vectorizing `resume_text`, a pre-processor masks emails, phone numbers, names, university names, and city tokens. In Week 4, we audit shortlist score distributions across cities and fresh-graduate cohorts (`years_exp == 0.0`) to ensure demographic parity / equal opportunity within acceptable tolerance.

### Graceful Fallback Policy (Embedding Model Failure)
If the local CPU embedding model fails to load, corrupts, times out (> 50 ms), or hits memory limits:
1. **Stage 1 fallback:** Bypass dense vector search and retrieve top-100 jobs using the **canonical skill inverted index + TF-IDF sparse cosine similarity** (pure `scikit-learn` / Python dict, < 15 ms).
2. **Stage 2 fallback:** Replace the embedding similarity component with calibrated **TF-IDF lexical similarity + deterministic taxonomy rule weights** (keeping the 0–100 scale and `score_breakdown` schema intact).
3. **Observability:** Set `"fallback_used": true` and `"model_version": "rule-tfidf-fallback-v1.0.0"` in the JSON response, emit a structured warning log for ops alerting, and return **HTTP `200`** with zero service outage.
