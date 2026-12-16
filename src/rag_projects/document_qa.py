"""Document Q&A (RAG) with hybrid retrieval and source citations.

Pipeline:  load -> chunk -> embed -> FAISS index (saved to disk)
Query:     dense search + BM25 keyword search -> reciprocal-rank fusion -> grounded answer
           with [n] citations (file + page). If the context lacks the answer, the model says so.

Replaces the original `02_rag_faiss` notebooks. Ingestion and querying are now separate,
so the index is built once and only *loaded* at question time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_community.vectorstores import FAISS  # the only langchain-community dependency
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from .config import Settings, get_embeddings, get_llm

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions using ONLY the numbered context passages below.\n"
            "Rules:\n"
            "- Cite the passages you used like [1] or [2][3].\n"
            "- If the context does not contain the answer, reply exactly: "
            '"I could not find that in the provided documents."\n'
            "- Do not use outside knowledge.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


@dataclass
class Answer:
    text: str
    sources: list[dict] = field(default_factory=list)


# --------------------------------------------------------------------------- ingestion
def _load_pdf(file: Path) -> list[Document]:
    """One Document per non-empty page, with 0-based `page` metadata."""
    reader = PdfReader(str(file))
    pages = ((i, page.extract_text() or "") for i, page in enumerate(reader.pages))
    return [
        Document(page_content=text, metadata={"source": str(file), "page": i})
        for i, text in pages
        if text.strip()
    ]


def _load_text(file: Path) -> list[Document]:
    return [Document(page_content=file.read_text(encoding="utf-8"), metadata={"source": str(file)})]


def load_documents(path: str | Path) -> list[Document]:
    """Load a single file or every supported file in a directory."""
    path = Path(path)
    files = (
        sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
        if path.is_dir()
        else [path]
    )
    if not files:
        raise FileNotFoundError(f"No .pdf/.txt/.md files found in {path}")

    docs: list[Document] = []
    for file in files:
        if not file.exists():
            raise FileNotFoundError(file)
        suffix = file.suffix.lower()
        if suffix == ".pdf":
            docs.extend(_load_pdf(file))
        elif suffix in {".txt", ".md"}:
            docs.extend(_load_text(file))
        else:
            raise ValueError(f"Unsupported file type: {file.suffix}")
    return docs


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def build_index(path: str | Path, index_dir: str | Path | None = None, embeddings=None) -> int:
    """Chunk + embed documents and persist a FAISS index. Returns the number of chunks."""
    settings = Settings()
    index_dir = Path(index_dir or settings.vectorstore_dir)
    chunks = split_documents(load_documents(path), settings.chunk_size, settings.chunk_overlap)
    store = FAISS.from_documents(chunks, embeddings or get_embeddings())
    index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir))
    return len(chunks)


def load_index(index_dir: str | Path | None = None, embeddings=None) -> FAISS:
    index_dir = Path(index_dir or Settings().vectorstore_dir)
    if not (index_dir / "index.faiss").exists():
        raise FileNotFoundError(f"No index at {index_dir}. Build one first: rag ingest <path-to-docs>")
    # The pickle is created by this project on the user's own machine, so loading it is safe.
    return FAISS.load_local(
        str(index_dir), embeddings or get_embeddings(), allow_dangerous_deserialization=True
    )


# --------------------------------------------------------------------------- retrieval
def reciprocal_rank_fusion(rankings: list[list[Document]], k: int = 60) -> list[Document]:
    """Merge several ranked lists. Score = sum(1 / (k + rank)); documents are keyed by content."""
    scores: dict[str, float] = {}
    by_key: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = doc.page_content
            by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return [by_key[key] for key in sorted(scores, key=scores.get, reverse=True)]


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens, so 'minute?' matches 'minute'."""
    return re.findall(r"\w+", text.lower())


def keyword_search(chunks: list[Document], question: str, k: int) -> list[Document]:
    """BM25 ranking over chunks; chunks with no query-term overlap are dropped."""
    if not chunks:
        return []
    bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
    return [chunks[i] for i in ranked if scores[i] > 0]


def hybrid_retrieve(store: FAISS, question: str, k: int = 4) -> list[Document]:
    """Dense (semantic) + BM25 (keyword) retrieval fused with RRF."""
    dense = store.similarity_search(question, k=k * 2)
    all_chunks = list(store.docstore._dict.values())  # noqa: SLF001 - FAISS exposes no public API
    sparse = keyword_search(all_chunks, question, k * 2)
    return reciprocal_rank_fusion([dense, sparse])[:k]


# --------------------------------------------------------------------------- generation
def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, start=1))


def describe_source(doc: Document) -> dict:
    meta = doc.metadata or {}
    page = meta.get("page")
    return {
        "file": Path(str(meta.get("source", "unknown"))).name,
        "page": page + 1 if isinstance(page, int) else None,
        "snippet": doc.page_content[:200].replace("\n", " "),
    }


def answer_question(question: str, store: FAISS, k: int = 4, llm=None) -> Answer:
    docs = hybrid_retrieve(store, question, k=k)
    chain = PROMPT | (llm or get_llm()) | StrOutputParser()
    text = chain.invoke({"context": format_context(docs), "question": question})
    return Answer(text=text.strip(), sources=[describe_source(d) for d in docs])
