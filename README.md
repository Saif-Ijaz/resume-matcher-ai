# Resume Matcher AI (`v1.0.0`)

Explainable, CPU-only **human-in-the-loop** resume-to-job matching microservice (`FastAPI` + `scikit-learn` + boundary-safe skill taxonomy + 4-layer PII & prompt-injection guardrails). Runs 100% offline with zero paid API keys.

> **Demo Walkthrough (3–5 min):** _[Add your Loom / Unlisted YouTube / Google Drive demo link here before creating Release v1.0.0]_

## Benchmark & Quality Summary

| Metric / Gate | Baseline (Keyword) | Hybrid Matcher (`hybrid-v1.0`) | Target / Status |
|---|---:|---:|---|
| **Precision@5** (`Golden Eval v1.0`, `N=120`) | 0.8000 | **0.8500** (`+0.0500`) | `>= 0.75` PASS |
| **NDCG@10** (`Golden Eval v1.0`, `N=120`) | 0.9017 | **0.9358** (`+0.0341`) | `>= 0.80` PASS |
| **Fresh-Grad `NDCG@10`** | 1.0000 | **0.9831** | `>= 0.80` PASS |
| **Hard-Neg FP Rate (`>= 60`)** | 0.0000 | **0.0000** | `<= 0.10` PASS |
| **Four-Fifths Fairness (`impact_ratio`, `N=300`)** | - | **0.945** | `>= 0.80` PASS |
| **FastAPI Latency (`N=100`, CPU)** | - | **4.34 ms p50 / 5.59 ms p95** | `< 25 ms` PASS |
| **Automated Pytest Gate** | - | **82 / 82 passed** (`7.87s`) | PASS |

## Repository Layout

```text
resume-matcher-ai/
├── config/
│   └── matcher_weights.json   # Externalized scoring weights & 55.0 guardrail cap
├── data/
│   ├── eval/                  # Frozen Golden Eval v1.0 JSONL + SHA-256 checksum
│   ├── synthetic/             # Deterministic seed=42 candidates, jobs & outcomes
│   └── taxonomy.json          # 69 canonical skills & 174 aliases
├── docs/                      # RFC-001, Golden Eval spec, Cost/Latency brief, Red-Team log
├── src/matcher/
│   ├── data_gen.py            # Seeded synthetic dataset generator
│   ├── taxonomy/              # Boundary-safe regex skill normalizer
│   ├── ranking/               # HybridMatcher (TF-IDF + taxonomy) & Golden Eval script
│   ├── safety/                # 4-layer PII/injection guardrails & Four-Fifths fairness
│   └── api/                   # FastAPI lifespan service (/healthz, /api/v1/match, /docs)
├── tests/                     # 82 unit, behavioral, eval-gate, safety, and API tests
├── MODEL_CARD.md              # Transparency card, intended use, drift alerts
├── RUNBOOK.md                 # 30-second MATCHER_MODE=deterministic_only rollback
├── CHANGELOG.md               # v1.0.0 release notes
├── requirements.txt           # Pinned CPU dependencies
└── .env.example               # Safe placeholder config (never commit real secrets)
```

## Quickstart (3-Step Setup & Test Run)

1. **Create a virtual environment and install pinned dependencies:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Verify deterministic data generation & run all 82 tests:**
   ```bash
   # Optional: regenerate synthetic JSONL (seed=42)
   # PYTHONPATH=src python -m matcher.data_gen
   pytest -v
   ```

3. **Launch the FastAPI microservice & open Swagger UI (`/docs`):**
   ```bash
   # Windows (PowerShell): $env:PYTHONPATH="src"
   PYTHONPATH=src uvicorn matcher.api.app:app --host 127.0.0.1 --port 8000
   # Open http://127.0.0.1:8000/docs or http://127.0.0.1:8000/healthz
   ```

## Governance & Rollback
- **Human-in-the-Loop Policy:** See [MODEL_CARD.md](MODEL_CARD.md) — this assistant is strictly decision-support and must **never** auto-reject applicants without human recruiter review.
- **30-Second Emergency Rollback:** See [RUNBOOK.md](RUNBOOK.md) — set `MATCHER_MODE=deterministic_only` to disable TF-IDF/LLM layers instantly while keeping deterministic skill matching online.
