"""Local project preflight checks. Run: python scripts/project_check.py"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    print("LangChain RAG project preflight")
    checks = {
        "Python package source": (ROOT / "src" / "rag_projects").is_dir(),
        "Sample documents": any((ROOT / "data" / "sample_docs").glob("*")),
        "Evaluation questions": (ROOT / "data" / "eval" / "gold_questions.json").is_file(),
        "Resume examples": any((ROOT / "data" / "resumes").glob("*.txt")),
        "OPENAI_API_KEY configured": bool(os.getenv("OPENAI_API_KEY")),
        "LangChain installed": importlib.util.find_spec("langchain_core") is not None,
        "Streamlit installed": importlib.util.find_spec("streamlit") is not None,
    }
    for label, passed in checks.items():
        print(f"[{'OK' if passed else '--'}] {label}")
    print("\nA missing API key is expected until you configure .env or your shell environment.")
    required = ("Python package source", "Sample documents", "Evaluation questions", "Resume examples")
    return 0 if all(checks[key] for key in required) else 1


if __name__ == "__main__":
    raise SystemExit(main())
