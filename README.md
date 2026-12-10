# Resume Matcher AI

Deterministic, CPU-only synthetic dataset generator and modular resume-matching pipeline (`src/matcher/`). Zero paid API keys required.

## Repository Layout

```text
resume-matcher-ai/
├── src/matcher/
│   ├── __init__.py
│   ├── data_gen.py        # Seeded synthetic candidates, jobs & outcomes
│   ├── taxonomy/          # Week 2 skill normalizer
│   ├── ranking/           # Week 3 hybrid matcher
│   ├── safety/            # Week 4 fairness & prompt guardrails
│   └── api/               # Week 3 FastAPI routes
├── tests/
│   └── test_data_gen.py   # Proves two runs with seed=42 match identically
├── data/synthetic/        # Generated JSONL files (candidates, jobs, outcomes)
├── requirements.txt       # Pinned dependencies (fastapi, pydantic, scikit-learn, pytest)
├── .env.example           # Placeholder config only — NEVER commit real keys
└── README.md              # 3-step setup & pytest run instructions
```

## Quickstart (3-Step Setup & Test Run)

1. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Generate the deterministic synthetic dataset (`seed=42`):**
   ```bash
   python -m matcher.data_gen
   ```
   *(If you haven't installed the package in editable mode, set `PYTHONPATH=src` before running `python -m matcher.data_gen`.)*

3. **Run the test suite to verify byte-identical reproducibility:**
   ```bash
   pytest -v
   ```
