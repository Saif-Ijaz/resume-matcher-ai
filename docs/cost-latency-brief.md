Cost, Latency & Caching Architecture Brief
System: Smart Resume-to-Job Matching Assistant (resume-matcher-ai)
Traffic Assumption: 100,000 candidate match page views per month (20 jobs displayed per search page; 2 jobs clicked for detailed career advice per view).

1. Measured Local Latency (N = 100 Requests to POST /api/v1/match)

Measured locally on CPU using FastAPI TestClient(app) with lifespan pre-loading (5 warm-up requests followed by 100 timed requests across 4 role payloads):

Server-Side Hybrid Matcher (reported latency_ms):
- min: 2.36 ms
- p50: 2.68 ms
- p95: 3.56 ms
- p99: 3.74 ms
- max: 3.75 ms

End-to-End FastAPI TestClient Round-Trip (HTTP validation + serialization + scoring):
- min: 3.79 ms
- p50: 4.34 ms
- p95: 5.59 ms
- p99: 5.70 ms
- max: 5.74 ms

Key Takeaway: Pre-fitting HybridMatcher and SkillNormalizer once inside FastAPI's lifespan keeps p95 latency at 5.59 ms (well under the 25 ms target and ~160x faster than a 900 ms LLM call).

2. Before vs. After Monthly Cost Math (100,000 Page Views/Month)

Unit Pricing Reference:
- Local CPU VPS (handles 100k+ requests): $25.00 / month
- LLM Career Tip Call (900 input tokens at $0.15/1M = $0.000135; 250 output tokens at $0.60/1M = $0.000150): $0.000285 per call (~900 ms p95)

(a) Naive Eager LLM (calls LLM for all 20 listed jobs on every page view):
- Total LLM calls/month: 100,000 views x 20 jobs = 2,000,000 calls/month
- Monthly LLM spend: 2,000,000 x $0.000285 = $570.00 / month
- Total monthly cost (LLM + $25 VPS): $595.00 / month
- List-page p95 latency: ~900 ms to 1,500+ ms waiting on external LLM fan-out

(b) Tiered Lazy LLM (only on 2 clicked jobs) + SHA-256 Cache (45% hit rate):
- List page (20 jobs): 0 LLM calls; served 100% by local CPU HybridMatcher ($25/mo VPS, 5.59 ms p95)
- Detail clicks before cache: 100,000 views x 2 clicks = 200,000 detail requests/month
- Cache miss rate (1 - 0.45 = 55%): 200,000 x 0.55 = 110,000 LLM calls/month
- Monthly LLM spend: 110,000 x $0.000285 = $31.35 / month
- Total monthly cost (LLM + $25 VPS): $56.35 / month

Net Impact:
- LLM Calls Reduced: 2,000,000 -> 110,000 calls/month (-94.5%)
- LLM Spend Reduced: $570.00 -> $31.35/month (saves $538.65/month, -94.5%)
- Total Infra + LLM Spend Reduced: $595.00 -> $56.35/month (saves $538.65/month, -90.5%)
- List-Page Latency: Drops from ~1,500 ms to 5.59 ms p95

3. Cache Key Design, Invalidation & Privacy Safety Rules

Cache Key Design:
- Key format: sha256(f"{sorted_normalized_skills}|{job_id}|{model_version}|{prompt_version}")
- Example inputs: "docker,fastapi,python|job_0007|hybrid-v1.0|advice-v1"
- Notice what is EXCLUDED from both the key and cached value: zero candidate_id, zero raw resume prose, zero names, CNICs, phone numbers, or emails. Because only canonical skill sets and job/model identifiers enter the cache, one user's private PII can never leak to another user.

Cache Invalidation & Safety Rules:
1. Job Specification Change: Whenever a recruiter edits a job's required_skills, preferred_skills, or title, include a job_updated_at / job_version counter in the key (or purge cache entries for that job_id) so candidates never receive stale missing-skill tips.
2. Model, Taxonomy, or Prompt Bump: Updating model_version (e.g., hybrid-v1.0 -> hybrid-v1.1), data/taxonomy.json, or the advice prompt automatically shifts the SHA-256 namespace and cleanly invalidates older entries.
3. Time-To-Live (TTL): Enforce a 7-day to 14-day TTL so cached career tips stay fresh and memory remains bounded.
4. Safety & Fallback Exclusion: Never write responses to the shared cache when injection_detected is True or used_fallback is True (such as during a temporary LLM timeout), preventing adversarial inputs or transient degraded responses from polluting cache hits for other users.
