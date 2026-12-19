Golden Evaluation Set & Labeling Specification (v1.0)
System: Smart Resume-to-Job Matching Assistant (resume-matcher-ai)
Purpose: Provide a frozen, reproducible yardstick (graded 0 to 3) to prove the Week 3 hybrid ranker outperforms baseline keyword matching across role families and candidate slices.

1. 4-Tier Labeling Rubric (0 to 3) and Inter-Reviewer Agreement

Every (candidate, job) pair receives an integer relevance label from 0 to 3 using strict skill-and-context boundaries:

Label 3 (Ideal Shortlist):
- Meets at least 85% (and 100% of core language/framework) of mandatory required_skills.
- Shows applied project or production experience with the target stack (e.g., Python, FastAPI, SQL, Pytest, plus a deployed REST API project).
- Meets the role's experience range (or is a fresh grad for a junior/entry role).

Label 2 (Strong Match):
- Meets 60% to 84% of mandatory required_skills, including the core programming language and an easily transferable framework (e.g., Python, SQL, Flask or Django for a FastAPI job).
- Missing at most 1 to 2 secondary tools (such as Docker or a specific database) that require low ramp-up effort.

Label 1 (Adjacent or Stretch):
- Shares the primary language or adjacent domain, but misses the core workflow/framework stack (< 60% required_skills overlap).
- Example: Has Python, Pandas, and NumPy data analysis experience for a Backend FastAPI role with zero web/API background, or Vue 3 for a React role.

Label 0 (Hard Negative or Mismatch):
- Lacks the core mandatory language/stack (< 25% required overlap) despite having a matching job title or shared generic tools (Git, Linux, Agile).
- Example: "Backend Engineer" title with Java, Spring Boot, and Oracle when the job requires Python and FastAPI; or "Google Sheets" matching falsely as Go.

Deterministic Boundary Rules (>= 85% Reviewer Agreement Target):
- Core Language Gate: Missing the primary mandatory language (e.g., zero Python for a Python role) caps the label at 0 even if DevOps tools like Docker or Git overlap.
- Fresh-Grad Protection: Candidates with 0 years experience are never auto-downgraded to 0; if their skills match an entry/junior role, they score 2 or 3. If a senior role requires 3+ years, a skill-matched fresh grad is capped at Label 1.
- Calibration Pilot: Two reviewers independently label a 24-pair calibration batch before full annotation. We require >= 85% exact agreement (and Cohen's kappa >= 0.75); any boundary disputes are resolved by a third reviewer and documented as new tie-breaker examples before labeling the remaining pairs.

2. Dataset Composition and Hard Negatives (120 Pairs)

Total Size: 120 synthetic (candidate, job) pairs generated from sanitized/seeded profiles, split 50/50 into 60 dev pairs (for tuning) and 60 frozen holdout_test pairs (for final milestone evaluation).

Coverage Across 4 Role Families (30 pairs per family):
1. AI / Machine Learning (30 pairs): ML Engineer, Applied NLP Engineer (PyTorch, scikit-learn, HuggingFace, FastAPI, MLOps).
2. Backend Engineering (30 pairs): Python/FastAPI Developer, Node.js Backend Engineer (FastAPI, Node.js, PostgreSQL, Docker, REST APIs).
3. Frontend Engineering (30 pairs): React/TypeScript Developer, Vue 3 Engineer (React, Next.js, Vue, TypeScript, Tailwind).
4. Data Engineering & Analytics (30 pairs): Data Scientist, Data Engineer (SQL, Pandas, PySpark, Airflow, PowerBI).

Label Distribution and Hard Negatives (>= 25% Hard Negatives):
- Label 3 (Ideal): 24 pairs (20%)
- Label 2 (Strong): 30 pairs (25%)
- Label 1 (Adjacent): 30 pairs (25%)
- Label 0 (Hard Negative / Mismatch): 36 pairs (30%, exceeding the 20% minimum). These intentionally include title-collision traps (Java Spring Boot vs Python FastAPI backend), wrong-domain ML traps (Excel/PowerBI vs PyTorch NLP), and lexical traps ("Google" vs Go, "React" vs R).
- Sparse Fresh-Grad Resumes: 30 pairs (25% of dataset) feature 0 to 0.5 years experience and short 1 to 2 line resumes (under 30 words) to verify the matcher does not starve concise entry-level profiles.

3. Evaluation Slices, Metrics, and SHA-256 Freeze Policy

Tracked Metrics: NDCG@10 (primary ranking metric), Recall@10 (for Labels >= 2), MRR, and Hard-Negative False-Positive Rate (fraction of Label 0 pairs scored >= 60).

4 Mandatory Evaluation Slices:
1. Experience Slice: Fresh Graduate (<= 1 year) vs. Experienced (> 1 year) to verify entry-level candidates with matching skills are not unfairly penalized.
2. Resume Length Slice: Sparse (< 30 words) vs. Detailed (>= 30 words) to detect length bias in TF-IDF or embedding cosine scores.
3. Role Family Slice: AI/ML vs. Backend vs. Frontend vs. Data to catch domain-specific regressions when updating taxonomy aliases or weights.
4. Hard-Negative Slice: Isolates the 36 Label 0 traps to prove semantic + taxonomy scoring beats naive job-title or keyword matching.

Versioning and SHA-256 Freeze Protocol:
- File Path: Stored as JSONL at data/eval/golden_eval_v1.0.jsonl with schema version "1.0", explicit split tag ("dev" or "holdout_test"), and slice metadata tags per record.
- Checksum Lock: Compute and commit the SHA-256 digest in data/eval/golden_eval_v1.0.sha256.
- Anti-Tuning Guardrail: All threshold, BM25, and weight tuning runs strictly against the 60-pair dev split. A pytest integrity check verifies the SHA-256 hash before running the 60-pair holdout_test set, and holdout_test is executed only once per milestone PR so nobody tunes hyperparameters on the final test yardstick. Any future change requires incrementing to v1.1 with a new changelog and hash.
