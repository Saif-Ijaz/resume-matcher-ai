"""Offline benchmark comparing Baseline keyword overlap vs. HybridMatcher on Golden Eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from matcher.ranking.hybrid_matcher import HybridMatcher, baseline_keyword_score

DEFAULT_EVAL_PATH = Path(__file__).resolve().parents[3] / "data" / "eval" / "golden_eval_v1.0.jsonl"
DEFAULT_SHA_PATH = Path(__file__).resolve().parents[3] / "data" / "eval" / "golden_eval_v1.0.sha256"


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_golden_checksum(
    eval_path: Path = DEFAULT_EVAL_PATH,
    sha_path: Path = DEFAULT_SHA_PATH,
) -> str:
    """Verify frozen Golden Eval JSONL matches its committed SHA-256 digest."""
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual = compute_sha256(eval_path)
    if actual != expected:
        raise ValueError(
            f"Golden eval checksum mismatch for {eval_path}: "
            f"expected {expected}, got {actual}."
        )
    return actual


def precision_at_k(labels: list[int], k: int = 5, relevant_min: int = 2) -> float:
    top = labels[:k]
    if not top:
        return 0.0
    return sum(1 for lbl in top if lbl >= relevant_min) / k


def ndcg_at_k(labels: list[int], k: int = 10) -> float:
    def _dcg(rels: list[int]) -> float:
        return sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(rels[:k]))

    dcg = _dcg(labels)
    idcg = _dcg(sorted(labels, reverse=True))
    return (dcg / idcg) if idcg > 0 else 0.0


def mrr(labels: list[int], relevant_min: int = 2) -> float:
    for idx, lbl in enumerate(labels, start=1):
        if lbl >= relevant_min:
            return 1.0 / idx
    return 0.0


def _evaluate_scorer(
    records: list[dict[str, Any]],
    scorer: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    by_job: dict[str, list[tuple[dict[str, Any], dict[str, Any], int, dict[str, Any]]]] = defaultdict(list)
    t0 = time.perf_counter()
    all_rows: list[tuple[int, float, bool]] = []

    for row in records:
        cand = row["candidate"]
        job = row["job"]
        label = int(row["label"])
        res = scorer(cand, job)
        by_job[job["job_id"]].append((cand, job, label, res))
        is_fresh = float(cand.get("years_exp", 0.0)) <= 1.0
        all_rows.append((label, float(res["score"]), is_fresh))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    p5_scores: list[float] = []
    ndcg10_scores: list[float] = []
    mrr_scores: list[float] = []
    fresh_ndcg: list[float] = []

    for job_items in by_job.values():
        ranked = sorted(
            job_items,
            key=lambda item: (-float(item[3]["score"]), str(item[0]["candidate_id"])),
        )
        labels = [item[2] for item in ranked]
        p5_scores.append(precision_at_k(labels, k=5))
        ndcg10_scores.append(ndcg_at_k(labels, k=10))
        mrr_scores.append(mrr(labels))

        fresh_items = [item for item in ranked if float(item[0].get("years_exp", 0.0)) <= 1.0]
        if any(item[2] >= 2 for item in fresh_items):
            fresh_ndcg.append(ndcg_at_k([item[2] for item in fresh_items], k=10))

    hard_negs = [score for lbl, score, _ in all_rows if lbl == 0]
    hard_neg_fp_rate = (
        sum(1 for s in hard_negs if s >= 60.0) / len(hard_negs) if hard_negs else 0.0
    )

    n_jobs = max(1, len(by_job))
    return {
        "precision_at_5": round(sum(p5_scores) / n_jobs, 4),
        "ndcg_at_10": round(sum(ndcg10_scores) / n_jobs, 4),
        "mrr": round(sum(mrr_scores) / n_jobs, 4),
        "fresh_grad_ndcg_10": round(sum(fresh_ndcg) / max(1, len(fresh_ndcg)), 4),
        "hard_neg_fp_rate": round(hard_neg_fp_rate, 4),
        "total_ms": round(elapsed_ms, 2),
    }


def evaluate_golden_benchmark(
    eval_path: Path = DEFAULT_EVAL_PATH,
    sha_path: Path = DEFAULT_SHA_PATH,
) -> dict[str, Any]:
    """Load frozen Golden Eval, verify checksum, and compare Baseline vs. HybridMatcher."""
    checksum = verify_golden_checksum(eval_path, sha_path)
    records = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    matcher = HybridMatcher()
    corpus_docs = [
        str(r["candidate"].get("resume_text", ""))
        + " "
        + " ".join(r["candidate"].get("raw_skills", []))
        for r in records
    ] + [
        str(r["job"].get("title", ""))
        + " "
        + str(r["job"].get("description", ""))
        + " "
        + " ".join(r["job"].get("required_skills", []))
        + " "
        + " ".join(r["job"].get("preferred_skills", []))
        for r in records
    ]
    matcher.fit(corpus_docs)

    baseline_metrics = _evaluate_scorer(records, baseline_keyword_score)
    hybrid_metrics = _evaluate_scorer(records, matcher.score_pair)

    return {
        "eval_path": str(eval_path),
        "sha256": checksum,
        "num_pairs": len(records),
        "num_jobs": len({r["job"]["job_id"] for r in records}),
        "baseline": baseline_metrics,
        "hybrid": hybrid_metrics,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    b = report["baseline"]
    h = report["hybrid"]
    lines = [
        f"Golden Eval v1.0 (`{report['num_pairs']}` pairs across `{report['num_jobs']}` jobs, SHA-256: `{report['sha256'][:12]}...`)",
        "",
        "| Metric | Baseline (Keyword Overlap) | Hybrid Matcher (`hybrid-v1.0`) | Delta |",
        "|---|---:|---:|---:|",
        f"| **Precision@5** | {b['precision_at_5']:.4f} | {h['precision_at_5']:.4f} | {h['precision_at_5'] - b['precision_at_5']:+.4f} |",
        f"| **NDCG@10** | {b['ndcg_at_10']:.4f} | {h['ndcg_at_10']:.4f} | {h['ndcg_at_10'] - b['ndcg_at_10']:+.4f} |",
        f"| **MRR** | {b['mrr']:.4f} | {h['mrr']:.4f} | {h['mrr'] - b['mrr']:+.4f} |",
        f"| **Fresh-Grad NDCG@10** | {b['fresh_grad_ndcg_10']:.4f} | {h['fresh_grad_ndcg_10']:.4f} | {h['fresh_grad_ndcg_10'] - b['fresh_grad_ndcg_10']:+.4f} |",
        f"| **Hard-Neg FP Rate (>=60)** | {b['hard_neg_fp_rate']:.4f} | {h['hard_neg_fp_rate']:.4f} | {h['hard_neg_fp_rate'] - b['hard_neg_fp_rate']:+.4f} |",
        f"| **Runtime (120 pairs)** | {b['total_ms']:.2f} ms | {h['total_ms']:.2f} ms | - |",
    ]
    return "\n".join(lines)


def _generate_frozen_eval_dataset(eval_path: Path, sha_path: Path) -> None:
    """Create the deterministic 120-pair Golden Evaluation Set v1.0 and lock SHA-256."""
    job_specs = [
        # AI / ML (3 jobs)
        ("eval_job_01", "ai_ml", "Junior Python ML Engineer", "Build classification pipelines and REST inference endpoints.", ["Python", "scikit-learn", "SQL", "FastAPI"], ["Docker", "Pytest"], 0.0),
        ("eval_job_02", "ai_ml", "Applied NLP Engineer", "Train transformer and text matching pipelines for hiring search.", ["Python", "NLP", "PyTorch", "scikit-learn"], ["HuggingFace", "FastAPI"], 2.0),
        ("eval_job_03", "ai_ml", "MLOps & Model Serving Engineer", "Containerize and deploy ML models on Kubernetes and AWS.", ["Python", "Docker", "Kubernetes", "AWS"], ["MLOps", "Linux"], 2.0),
        # Backend (3 jobs)
        ("eval_job_04", "backend", "Python FastAPI Backend Engineer", "Design REST APIs backed by PostgreSQL and automated tests.", ["Python", "FastAPI", "PostgreSQL", "Pytest"], ["Docker", "REST API"], 1.0),
        ("eval_job_05", "backend", "Node.js API Engineer", "Develop scalable TypeScript microservices with Postgres and Redis.", ["Node.js", "TypeScript", "PostgreSQL", "REST API"], ["Docker", "Redis"], 1.5),
        ("eval_job_06", "backend", "Go Systems Backend Engineer", "Build low-latency microservices in Go with Docker and gRPC.", ["Go", "Docker", "PostgreSQL", "Linux"], ["Kubernetes", "gRPC"], 2.0),
        # Frontend (3 jobs)
        ("eval_job_07", "frontend", "React TypeScript Engineer", "Create responsive dashboards with React, TypeScript, and Tailwind.", ["React", "TypeScript", "HTML", "CSS"], ["Redux", "Tailwind"], 1.0),
        ("eval_job_08", "frontend", "Vue.js Frontend Developer", "Build single-page web apps in Vue 3, JavaScript, and REST APIs.", ["Vue.js", "JavaScript", "HTML", "CSS"], ["TypeScript", "Git"], 1.0),
        ("eval_job_09", "frontend", "Next.js Full-Stack Frontend Engineer", "Deliver SSR web portals using Next.js, React, and TypeScript.", ["Next.js", "React", "TypeScript", "Tailwind"], ["Node.js", "GraphQL"], 1.5),
        # Data (3 jobs)
        ("eval_job_10", "data", "Data Analyst (SQL & Python)", "Analyze funnel metrics with SQL, Python, Pandas, and Power BI.", ["SQL", "Python", "Pandas", "Power BI"], ["Matplotlib", "Git"], 0.0),
        ("eval_job_11", "data", "Data Engineer (Spark & Airflow)", "Build ETL batch pipelines using Apache Spark, Airflow, and SQL.", ["Apache Spark", "Airflow", "SQL", "Python"], ["AWS", "PostgreSQL"], 2.0),
        ("eval_job_12", "data", "Applied Data Scientist", "Run experimentation, regression, and feature engineering in Python.", ["Python", "Pandas", "scikit-learn", "SQL"], ["SciPy", "XGBoost"], 1.5),
    ]

    templates_by_family: dict[str, list[tuple[int, str, list[str], float, str]]] = {
        "ai_ml": [
            (3, "ideal_alias", ["py", "sklearn", "structured query language", "fast api", "docker-compose", "py.test"], 2.5, "Delivered production ML pipelines and FastAPI model microservices tested with Pytest and Docker."),
            (3, "ideal_exact", ["Python3", "Scikit Learn", "SQL", "FastAPI", "PyTorch", "Natural Language Processing", "Kubernetes", "AWS"], 3.0, "Built NLP matching models in PyTorch and scikit-learn deployed via FastAPI on Kubernetes and AWS."),
            (2, "strong_transfer", ["python ", "scikit learn", "PostgreSQL", "Flask", "Docker"], 1.5, "Built ML scoring REST microservices in Python and Flask backed by SQL and scikit-learn."),
            (2, "fresh_grad_sparse", ["Python", "sklearn", "SQL", "FastAPI"], 0.0, "Fresh graduate: Python FastAPI ML project with scikit-learn and SQL."),
            (2, "strong_adjacent_ml", ["Python", "PyTorch", "Hugging Face", "Transformers", "Linux"], 2.0, "Applied ML engineer training NLP transformers in PyTorch with Linux deployment experience."),
            (1, "adjacent_analytics", ["Python", "Pandas", "NumPy", "Matplotlib"], 1.5, "Data analyst writing Python Pandas scripts and charts with zero API or model serving work."),
            (1, "adjacent_devops", ["Docker", "Linux", "Git", "AWS", "Bash"], 2.5, "Cloud sysadmin managing Linux servers, AWS infrastructure, and Docker containers."),
            (0, "hard_neg_title_trap", ["Java", "Spring Boot", "Oracle", "REST API", "Git", "Docker"], 3.0, "Senior Backend ML Platform Engineer building Java Spring Boot microservices and Oracle APIs."),
            (0, "hard_neg_bi_trap", ["Power BI", "Excel", "Tableau", "SQL"], 2.0, "ML Analytics Lead creating executive dashboards in Excel, Tableau, and Power BI."),
            (0, "hard_neg_fresh_trap", ["HTML5", "CSS3", "JavaScript", "Google Sheets"], 0.0, "Fresh grad interested in AI; proficient in HTML, CSS, and Google Sheets."),
        ],
        "backend": [
            (3, "ideal_alias", ["Python3", "fast api", "Postgres", "py.test", "docker ", "Restful APIs"], 2.0, "Backend engineer building FastAPI REST APIs with PostgreSQL, Pytest, and Docker."),
            (3, "ideal_node_go", ["NodeJS", "TS", "psql", "rest apis", "golang", "docker-compose", "Ubuntu", "Redis"], 3.0, "Systems backend developer shipping Node.js TypeScript and Go services on Postgres and Linux."),
            (2, "strong_transfer", ["Python", "Django", "Postgres", "Pytest", "REST API"], 1.5, "Developed REST microservices with Python, Django REST Framework, PostgreSQL, and Pytest."),
            (2, "fresh_grad_sparse", ["Python", "FastAPI", "Postgres", "Pytest"], 0.0, "CS graduate with FastAPI, Postgres, and Pytest REST API coursework."),
            (2, "strong_partial", ["Node.js", "JavaScript", "TypeScript", "PostgreSQL", "Express.js"], 2.0, "Built TypeScript Express and Node.js backend services with PostgreSQL."),
            (1, "adjacent_python", ["Python", "Pandas", "NumPy", "SQLite"], 1.0, "Python scripting and local SQLite data processing without web APIs or Postgres."),
            (1, "adjacent_frontend", ["ReactJS", "TypeScript", "HTML5", "CSS3", "REST API"], 2.0, "Frontend engineer consuming REST APIs using React and TypeScript."),
            (0, "hard_neg_java_backend", ["Java", "Spring Boot", "MySQL", "REST API", "Docker", "Git"], 4.0, "Backend Engineer specializing in Java Spring Boot REST APIs, MySQL, and Docker."),
            (0, "hard_neg_go_google", ["Google Cloud", "Google Sheets", "HTML", "CSS"], 1.5, "Backend Coordinator managing Google Cloud billing, good documentation, and Google Sheets."),
            (0, "hard_neg_dotnet", ["C#", ".NET", "ASP.NET Core", "SQL"], 3.0, "Backend API Engineer developing enterprise ASP.NET Core C# microservices."),
        ],
        "frontend": [
            (3, "ideal_alias", ["ReactJS", "TS", "HTML5", "CSS3", "Tailwind CSS", "Redux", "NextJS"], 2.5, "Frontend engineer building Next.js, React, TypeScript, and Tailwind CSS interfaces."),
            (3, "ideal_vue", ["Vue 3", "JS", "HTML5", "CSS3", "TypeScript", "Git"], 2.0, "UI developer delivering Vue 3 and TypeScript single-page applications."),
            (2, "strong_transfer", ["React.js", "JavaScript", "HTML", "CSS", "Tailwind"], 1.5, "Frontend developer building responsive React and Tailwind web apps."),
            (2, "fresh_grad_sparse", ["React", "TypeScript", "HTML", "CSS"], 0.0, "Fresh grad with React, TypeScript, HTML, and CSS portfolio projects."),
            (2, "strong_vue_js", ["VueJS", "JavaScript", "HTML5", "CSS3"], 1.0, "Built interactive dashboards using Vue.js, JavaScript, HTML, and CSS."),
            (1, "adjacent_angular", ["Angular", "TypeScript", "HTML", "CSS"], 2.0, "Angular frontend engineer working with TypeScript templates."),
            (1, "adjacent_backend", ["Node.js", "Express.js", "PostgreSQL", "Git"], 2.0, "Node.js backend developer maintaining database APIs."),
            (0, "hard_neg_java_title", ["Java", "Spring Boot", "PostgreSQL", "Docker"], 3.0, "Full-Stack Frontend-Supporting Engineer writing Java Spring Boot backend jobs."),
            (0, "hard_neg_r_trap", ["R Language", "SPSS", "Excel"], 2.0, "Research analyst running statistical tests in R and Excel."),
            (0, "hard_neg_devops", ["Terraform", "Kubernetes", "AWS", "Linux"], 3.0, "Site Reliability Engineer automating Terraform and Kubernetes infrastructure."),
        ],
        "data": [
            (3, "ideal_alias", ["Structured Query Language", "py", "pd", "PowerBI", "PySpark", "Apache Airflow", "sklearn"], 2.5, "Data specialist building SQL, Pandas, Spark, Airflow ETL pipelines, and Power BI dashboards."),
            (3, "ideal_ds", ["Python3", "Pandas", "Scikit-Learn", "psql", "SciPy", "XGBoost", "Matplotlib"], 3.0, "Data scientist running regression, XGBoost, and SQL pipelines in Python."),
            (2, "strong_transfer", ["SQL", "Python", "Pandas", "Tableau", "Git"], 1.0, "Data analyst building SQL queries, Python Pandas transforms, and Tableau reports."),
            (2, "fresh_grad_sparse", ["SQL", "Python", "Pandas", "Power BI"], 0.0, "Fresh graduate: SQL, Python, Pandas, and Power BI analytics project."),
            (2, "strong_etl", ["PySpark", "Airflow", "SQL", "Python", "AWS"], 2.0, "Built cloud ETL pipelines on AWS with PySpark, Airflow, and SQL."),
            (1, "adjacent_python_web", ["Python", "Django", "HTML", "CSS"], 1.5, "Python web developer building Django templates with minimal analytics."),
            (1, "adjacent_bi_only", ["Power BI", "Excel", "Google Sheets"], 2.0, "Business reporting analyst creating Excel and Power BI charts without Python or SQL."),
            (0, "hard_neg_frontend_title", ["React", "TypeScript", "CSS3", "Tailwind"], 2.5, "Data Visualization Frontend Engineer styling React and Tailwind UI components."),
            (0, "hard_neg_cpp_title", ["C++", "C#", ".NET", "Linux"], 3.0, "High-Frequency Data Systems Engineer coding C++ and .NET desktop tools."),
            (0, "hard_neg_fresh_trap", ["Java", "Android", "Git"], 0.0, "Computer science student building Android apps in Java."),
        ],
    }

    records: list[dict[str, Any]] = []
    for job_id, family, title, desc, req_skills, pref_skills, min_exp in job_specs:
        job_obj = {
            "job_id": job_id,
            "role_family": family,
            "title": title,
            "description": desc,
            "required_skills": req_skills,
            "preferred_skills": pref_skills,
            "min_exp": min_exp,
        }
        cand_templates = templates_by_family[family]
        for idx, (label, tag, raw_skills, years_exp, resume_text) in enumerate(cand_templates, start=1):
            split = "dev" if int(job_id.split("_")[-1]) % 2 == 1 else "holdout_test"
            records.append(
                {
                    "eval_version": "1.0",
                    "split": split,
                    "role_family": family,
                    "slice_tag": tag,
                    "label": label,
                    "candidate": {
                        "candidate_id": f"{job_id}_cand_{idx:02d}",
                        "years_exp": years_exp,
                        "raw_skills": raw_skills,
                        "resume_text": resume_text,
                    },
                    "job": job_obj,
                }
            )

    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with eval_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    digest = compute_sha256(eval_path)
    sha_path.write_text(f"{digest}  {eval_path.name}\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Baseline vs. HybridMatcher on Golden Eval.")
    parser.add_argument("--build", action="store_true", help="Regenerate frozen eval dataset and SHA-256")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--sha-path", type=Path, default=DEFAULT_SHA_PATH)
    args = parser.parse_args(argv)

    if args.build:
        _generate_frozen_eval_dataset(args.eval_path, args.sha_path)

    report = evaluate_golden_benchmark(args.eval_path, args.sha_path)
    print(format_markdown_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
