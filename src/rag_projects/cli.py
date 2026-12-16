"""Command-line interface:  python -m rag_projects.cli <command>   (or just `rag <command>`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import MissingAPIKeyError


def _cmd_basics(args: argparse.Namespace) -> None:
    from . import basics

    print(basics.explain(args.topic))
    print("\nSkills:", basics.skills_for_role(args.role).skills)


def _cmd_init_db(args: argparse.Namespace) -> None:
    from .sample_data import build_sample_db

    print(f"Created synthetic database at {build_sample_db(args.path)}")


def _cmd_ingest(args: argparse.Namespace) -> None:
    from .document_qa import build_index

    n = build_index(args.path, args.index_dir)
    print(f"Indexed {n} chunks from {args.path}")


def _cmd_ask(args: argparse.Namespace) -> None:
    from .document_qa import answer_question, load_index

    result = answer_question(args.question, load_index(args.index_dir), k=args.k)
    print(result.text, "\n\nSources:")
    for i, s in enumerate(result.sources, start=1):
        page = f", p.{s['page']}" if s["page"] else ""
        print(f"  [{i}] {s['file']}{page}: {s['snippet']}...")


def _cmd_sql(args: argparse.Namespace) -> None:
    from .sql_qa import ask_database

    result = ask_database(args.question)
    print(f"SQL:    {result.sql}\nRows:   {len(result.rows)}\n\n{result.answer}")


def _cmd_resumes(args: argparse.Namespace) -> None:
    from .resume_search import ResumeIndex, match_candidates

    for m in match_candidates(ResumeIndex(args.dir), args.job, top_n=args.top):
        a = m.assessment
        print(f"\n{m.file}  similarity={m.similarity}  fit={a.fit_score}/100  ({a.name})")
        print(f"  strengths: {', '.join(a.strengths)}\n  gaps:      {', '.join(a.gaps)}")


def _cmd_eval(args: argparse.Namespace) -> None:
    from .document_qa import load_index
    from .evaluate import evaluate_retrieval, load_gold

    report = evaluate_retrieval(load_index(args.index_dir), load_gold(args.gold), k=args.k)
    print(
        f"questions={report.n_questions}  hit_rate@{report.k}={report.hit_rate:.2f}  "
        f"MRR@{report.k}={report.mrr:.2f}"
    )
    for q in report.misses:
        print("  MISS:", q)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="LangChain RAG projects")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("basics", help="LangChain fundamentals demo")
    p.add_argument("--topic", default="photosynthesis")
    p.add_argument("--role", default="Data Engineer")
    p.set_defaults(func=_cmd_basics)

    p = sub.add_parser("init-db", help="Create the synthetic SQLite demo database")
    p.add_argument("--path", default="data/bank.db")
    p.set_defaults(func=_cmd_init_db)

    p = sub.add_parser("ingest", help="Build the FAISS index from a file or folder")
    p.add_argument("path", type=Path)
    p.add_argument("--index-dir", type=Path, default=None)
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("ask", help="Ask a question about the indexed documents")
    p.add_argument("question")
    p.add_argument("--index-dir", type=Path, default=None)
    p.add_argument("-k", type=int, default=4)
    p.set_defaults(func=_cmd_ask)

    p = sub.add_parser("sql", help="Ask a question about the SQL database")
    p.add_argument("question")
    p.set_defaults(func=_cmd_sql)

    p = sub.add_parser("resumes", help="Rank resumes against a job description")
    p.add_argument("job", help="Job description text")
    p.add_argument("--dir", type=Path, default=Path("data/resumes"))
    p.add_argument("--top", type=int, default=3)
    p.set_defaults(func=_cmd_resumes)

    p = sub.add_parser("eval", help="Evaluate retrieval quality on the gold question set")
    p.add_argument("--gold", type=Path, default=Path("data/eval/gold_questions.json"))
    p.add_argument("--index-dir", type=Path, default=None)
    p.add_argument("-k", type=int, default=4)
    p.set_defaults(func=_cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except MissingAPIKeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
