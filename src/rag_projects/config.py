"""Central configuration. All secrets come from environment variables / a local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class MissingAPIKeyError(RuntimeError):
    """Raised when an OpenAI key is needed but not configured."""


@dataclass(frozen=True)
class Settings:
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    vectorstore_dir: Path = field(
        default_factory=lambda: Path(os.getenv("VECTORSTORE_DIR", "vectorstore/db_faiss"))
    )
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///data/bank.db"))
    chunk_size: int = 1000
    chunk_overlap: int = 200


def require_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise MissingAPIKeyError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def get_llm(temperature: float = 0.0):
    """Chat model used for generation (imported lazily so tests don't need a key)."""
    from langchain_openai import ChatOpenAI

    require_api_key()
    return ChatOpenAI(model=Settings().chat_model, temperature=temperature)


def get_embeddings():
    """Embedding model used for vector search."""
    from langchain_openai import OpenAIEmbeddings

    require_api_key()
    return OpenAIEmbeddings(model=Settings().embedding_model)
