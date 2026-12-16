"""Retrieval evaluation: does the right passage come back for each question?

A small gold set (``data/eval/gold_questions.json``) lists questions and a keyword that must
appear in a correct passage. We report:

* hit-rate@k  - fraction of questions where a relevant chunk is in the top-k results
* MRR@k       - mean reciprocal rank of the first relevant chunk

This measures *retrieval* only (no LLM calls), so it is cheap and deterministic. Run it after
changing chunk size, embedding model, or retrieval strategy to see whether quality moved.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from langchain_community.vectorstores import FAISS

from .document_qa import hybrid_retrieve


@dataclass
class EvalReport:
    n_questions: int
    k: int
    hit_rate: float
    mrr: float
    misses: list[str]


def load_gold(path: str | Path) -> list[dict]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in items:
        if "question" not in item or "expected_keyword" not in item:
            raise ValueError(f"Gold item needs 'question' and 'expected_keyword': {item}")
    return items


def evaluate_retrieval(store: FAISS, gold: list[dict], k: int = 4, retriever=None) -> EvalReport:
    retrieve = retriever or (lambda q: hybrid_retrieve(store, q, k=k))
    hits, reciprocal, misses = 0, 0.0, []
    for item in gold:
        keyword = item["expected_keyword"].lower()
        docs = retrieve(item["question"])
        rank = next((i for i, d in enumerate(docs[:k], start=1) if keyword in d.page_content.lower()), None)
        if rank:
            hits += 1
            reciprocal += 1.0 / rank
        else:
            misses.append(item["question"])
    n = len(gold)
    return EvalReport(
        n_questions=n,
        k=k,
        hit_rate=hits / n if n else 0.0,
        mrr=reciprocal / n if n else 0.0,
        misses=misses,
    )
