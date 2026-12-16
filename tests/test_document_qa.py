import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag_projects.document_qa import (
    answer_question,
    build_index,
    describe_source,
    format_context,
    hybrid_retrieve,
    keyword_search,
    load_documents,
    load_index,
    reciprocal_rank_fusion,
    split_documents,
    tokenize,
)
from rag_projects.evaluate import evaluate_retrieval, load_gold


def test_rrf_prefers_docs_ranked_high_in_both_lists():
    a, b, c = (Document(page_content=x) for x in "abc")
    fused = reciprocal_rank_fusion([[a, b, c], [b, a]])
    assert [d.page_content for d in fused][:2] in (["a", "b"], ["b", "a"])
    assert {d.page_content for d in fused} == {"a", "b", "c"}


def test_load_documents_directory_and_errors(root, tmp_path):
    docs = load_documents(root / "data" / "sample_docs")
    assert docs and "Northwind" in docs[0].page_content
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)  # empty directory
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing.pdf")


@pytest.fixture
def store(root, embeddings):
    docs = load_documents(root / "data" / "sample_docs")
    return FAISS.from_documents(split_documents(docs, 300, 50), embeddings)


def test_hybrid_retrieve_finds_keyword_chunk(store):
    # Fake embeddings carry no meaning, so check the keyword side directly (punctuation-safe)...
    chunks = list(store.docstore._dict.values())
    top = keyword_search(chunks, "What is the API rate limit of 600 per minute?", k=3)
    assert any("600 per minute" in d.page_content for d in top)
    # ...and that hybrid retrieval returns k fused results.
    assert len(hybrid_retrieve(store, "API rate limit?", k=3)) == 3


def test_tokenize_strips_punctuation():
    assert tokenize("Minute? AES-256, yes!") == ["minute", "aes", "256", "yes"]


def test_answer_has_text_and_sources(store, fake_llm):
    result = answer_question("How are backups handled?", store, k=3, llm=fake_llm("Every 6 hours [1]."))
    assert result.text == "Every 6 hours [1]."
    assert len(result.sources) == 3
    assert result.sources[0]["file"] == "northwind_support_handbook.md"


def test_describe_source_converts_zero_based_page():
    doc = Document(page_content="hello", metadata={"source": "/x/y/book.pdf", "page": 0})
    assert describe_source(doc) == {"file": "book.pdf", "page": 1, "snippet": "hello"}


def test_format_context_numbers_passages():
    out = format_context([Document(page_content="one"), Document(page_content="two")])
    assert out == "[1] one\n\n[2] two"


def test_build_and_load_index_roundtrip(root, tmp_path, embeddings):
    n = build_index(root / "data" / "sample_docs", tmp_path / "idx", embeddings)
    assert n >= 1
    assert load_index(tmp_path / "idx", embeddings).index.ntotal == n


def test_load_index_missing(tmp_path, embeddings):
    with pytest.raises(FileNotFoundError, match="rag ingest"):
        load_index(tmp_path / "nothing", embeddings)


def test_evaluate_retrieval_metrics(store, root):
    gold = load_gold(root / "data" / "eval" / "gold_questions.json")
    report = evaluate_retrieval(store, gold, k=4)
    assert report.n_questions == len(gold) == 10
    # BM25 keyword matching carries the fusion even with meaningless fake embeddings.
    assert report.hit_rate >= 0.5
    assert 0.0 <= report.mrr <= 1.0


def test_evaluate_with_stub_retriever_exact_numbers(store):
    gold = [
        {"question": "q1", "expected_keyword": "alpha"},
        {"question": "q2", "expected_keyword": "zzz"},
    ]
    retriever = lambda q: [Document(page_content="beta"), Document(page_content="alpha here")]  # noqa: E731
    report = evaluate_retrieval(store, gold, k=2, retriever=retriever)
    assert report.hit_rate == 0.5 and report.mrr == 0.25 and report.misses == ["q2"]


def test_load_gold_validates(tmp_path):
    bad = tmp_path / "g.json"
    bad.write_text('[{"question": "only question"}]')
    with pytest.raises(ValueError):
        load_gold(bad)
