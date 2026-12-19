# On-Call Emergency Rollback Runbook (`RUNBOOK.md`)

**Service:** `resume-matcher-ai` FastAPI Matching Service (`src/matcher/api/app.py`)  
**Policy:** This system is a **human-in-the-loop decision-support tool** — never allow degraded ML/LLM layers to auto-reject candidates or block `/api/v1/match` availability.

---

## 30-Second Emergency Rollback (Disable ML/LLM Layers Instantly)

If any production alert fires (`p95_latency > 200ms`, `score_distribution PSI > 0.20`, `http_5xx_rate > 1%`, or upstream LLM outage/hallucination), switch immediately to pure deterministic canonical skill + experience matching:

### Step 1: Toggle Runtime Feature Flags (10 seconds)
Set `MATCHER_MODE=deterministic_only` (disables TF-IDF cosine scoring in `HybridMatcher`) and clear `LLM_API_KEY` (forces deterministic offline skill-gap tips in `guardrails.py`):

```powershell
# Windows PowerShell / Process Env Rollback
$env:MATCHER_MODE = "deterministic_only"
$env:LLM_API_KEY = ""
```

*(Linux / Container / `.env` equivalent:)*
```bash
export MATCHER_MODE="deterministic_only"
export LLM_API_KEY=""
```

### Step 2: Reload Uvicorn / Service Worker (10 seconds)
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn matcher.api.app:app --host 127.0.0.1 --port 8000
```

### Step 3: Verify Service & Deterministic Behavior (10 seconds)
1. **Health check (`/healthz`):**
   ```bash
   curl -s http://127.0.0.1:8000/healthz
   # Expected HTTP 200: {"status": "ok", "model_version": "hybrid-v1.0"}
   ```
2. **Smoke test (`POST /api/v1/match`):** Confirm `"semantic": 0.0` in `score_breakdown`, HTTP `200`, and latency `< 10 ms`:
   ```bash
   curl -s -X POST http://127.0.0.1:8000/api/v1/match \
     -H "Content-Type: application/json" \
     -d '{"candidate_resume":"Python FastAPI developer","candidate_years_exp":2.0,"job_title":"Backend Engineer","required_skills":["python","fastapi"],"preferred_skills":["docker"]}'
   ```
3. **Full Regression Gate (`pytest`):**
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```

---

## Full Git Code Rollback (If a Bad Commit Reached `main`)
If configuration rollback is insufficient due to a broken schema or code regression:
```bash
git checkout main
git pull origin main
git revert --no-edit HEAD
git push origin main
```
