"""API-free demo implementations for the project.

These deterministic helpers let the complete UI run without an OpenAI key or network.
They do not replace or modify the original LangChain/OpenAI implementations.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from collections import Counter

from .config import PROJECT_ROOT
from .document_qa import Answer, describe_source, load_documents, split_documents
from .config import Settings
from .sample_data import build_sample_db

STOP_WORDS = {"the", "a", "an", "and", "or", "is", "are", "what", "how", "which", "who", "when", "where", "does", "do", "for", "to", "of", "in", "on", "with", "me", "about", "please", "tell"}

def _tokens(value: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9_]+", value.lower()) if w not in STOP_WORDS and len(w) > 1]

def answer_documents(question: str, path: str | Path, k: int = 4) -> Answer:
    """Local keyword-ranked extractive Q&A. Every claim is copied from retrieved text."""
    docs = load_documents(path)
    chunks = split_documents(docs, Settings().chunk_size, Settings().chunk_overlap)
    query = set(_tokens(question))
    ranked: list[tuple[float, int, object]] = []
    for i, doc in enumerate(chunks):
        words = _tokens(doc.page_content)
        counts = Counter(words)
        overlap = sum(counts[t] for t in query)
        if overlap:
            # Mildly favor focused passages instead of very long chunks.
            score = overlap / max(1, len(words) ** 0.35)
            ranked.append((score, i, doc))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    selected = [x[2] for x in ranked[:max(1, k)]]
    if not selected:
        return Answer("I could not find that in the provided documents.", [])
    parts = []
    for i, doc in enumerate(selected, 1):
        excerpt = doc.page_content.strip().replace("\x00", "")
        # Keep readable, source-grounded excerpts; no generative paraphrase is implied.
        if len(excerpt) > 650:
            excerpt = excerpt[:647].rsplit(" ", 1)[0] + "..."
        parts.append(f"[{i}] {excerpt}")
    return Answer("Offline extractive result (verbatim passages):\n\n" + "\n\n".join(parts), [describe_source(d) for d in selected])

@dataclass
class OfflineSQLResult:
    question: str
    sql: str
    columns: list[str]
    rows: list[tuple]
    answer: str

def ensure_demo_database() -> Path:
    path = PROJECT_ROOT / "data" / "bank.db"
    if not path.exists():
        build_sample_db(path)
    return path

def query_database_offline(question: str) -> OfflineSQLResult:
    """Run a small, allow-listed set of read-only SQL reports on bundled synthetic data."""
    db = ensure_demo_database()
    q = question.lower()
    choices = [
        (("average balance", "highest average balance", "region"), "SELECT region, ROUND(AVG(balance), 2) AS average_balance FROM customers GROUP BY region ORDER BY average_balance DESC LIMIT 100", "Average customer balance grouped by region."),
        (("customer count", "how many customers", "number of customers"), "SELECT COUNT(*) AS customer_count FROM customers", "Total number of customers."),
        (("high risk", "risk applicants", "risk by state"), "SELECT state, COUNT(*) AS high_risk_applicants FROM loan_applicants WHERE risk_flag = 1 GROUP BY state ORDER BY high_risk_applicants DESC LIMIT 100", "High-risk loan applicants grouped by state."),
        (("average income", "income by state"), "SELECT state, ROUND(AVG(income), 2) AS average_income FROM loan_applicants GROUP BY state ORDER BY average_income DESC LIMIT 100", "Average applicant income grouped by state."),
        (("job classification", "customers by job"), "SELECT job_classification, COUNT(*) AS customers FROM customers GROUP BY job_classification ORDER BY customers DESC LIMIT 100", "Customer counts by job classification."),
    ]
    match = next((item for item in choices if any(term in q for term in item[0])), None)
    if not match:
        return OfflineSQLResult(question, "-- No matching offline report", [], [], "I can't map that question to one of the built-in offline reports. Try asking about average balance by region, customer count, high-risk applicants by state, average income by state, or job classification.")
    _, sql, explanation = match
    with sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) as conn:
        cur = conn.execute(sql)
        columns = [c[0] for c in cur.description or []]
        rows = cur.fetchall()
    return OfflineSQLResult(question, sql, columns, rows, explanation)

@dataclass
class OfflineResumeMatch:
    file: str
    name: str
    score: int
    matched_skills: list[str]
    missing_terms: list[str]
    summary: str

def match_resumes_offline(job_description: str, resumes_dir: str | Path | None = None, top_n: int = 6) -> list[OfflineResumeMatch]:
    """Transparent keyword overlap; not an automated hiring recommendation."""
    folder = Path(resumes_dir or PROJECT_ROOT / "data" / "resumes")
    if not folder.exists():
        raise FileNotFoundError(folder)
    job_terms = set(_tokens(job_description))
    results = []
    for file in sorted(folder.glob("*.txt")):
        body = file.read_text(encoding="utf-8", errors="replace")
        body_terms = set(_tokens(body))
        matched = sorted(job_terms & body_terms)
        missing = sorted(job_terms - body_terms)
        score = round(100 * len(matched) / max(1, len(job_terms)))
        name_match = re.search(r"(?im)^(?:name\s*:\s*)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s*$", body)
        name = name_match.group(1) if name_match else file.stem.replace("_", " ").title()
        results.append(OfflineResumeMatch(file.name, name, score, matched[:20], missing[:20], "Keyword overlap only; review the original resume before making any decision."))
    return sorted(results, key=lambda x: (-x.score, x.file))[:top_n]

def offline_basics(topic: str, role: str = "learner") -> str:
    return (f"Offline learning note for {role}: {topic}.\n\n"
            "This mode does not call a language model. It is a local placeholder to verify the interface and workflow. "
            "For a generated explanation, configure an OpenAI API key and use the original LangChain functions.")
