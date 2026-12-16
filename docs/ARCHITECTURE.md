# Architecture and engineering notes

## Scope

This repository contains several LangChain learning projects presented as one Python package:

- `basics.py`: LCEL prompts, streaming, output parsing, and Pydantic structured output.
- `document_qa.py`: PDF/TXT/Markdown ingestion, recursive chunking, FAISS embeddings, BM25 keyword retrieval, reciprocal-rank fusion, and cited answers.
- `sql_qa.py`: schema inspection, structured SQL generation, SQL validation, bounded result sets, and read-only SQLite execution.
- `resume_search.py`: semantic resume retrieval, structured job-fit assessment, and interview question generation.
- `evaluate.py`: retrieval hit-rate@k and mean reciprocal rank.
- `sample_data.py`: reproducible synthetic SQLite data.
- `cli.py`: command-line entry point.
- `app.py` and `app_pro.py`: Streamlit interfaces that call the Python modules directly.

## Request flow: document RAG

```text
PDF / TXT / MD
      |
      v
Document loader -> Recursive chunker -> Embedding model
                                           |
                                           v
                                     FAISS index
                                           |
Question -> Dense retrieval + BM25 -> Reciprocal-rank fusion
                                           |
                                           v
                                Context-grounded LLM answer
                                           |
                                           v
                              Answer + source metadata
```

## Request flow: text-to-SQL

```text
Question -> schema + sample rows -> structured SQL proposal
                                      |
                                      v
                              SQL safety validation
                               /             \
                            reject           accept
                                              |
                                   read-only connection
                                              |
                                      bounded results
                                              |
                                      grounded summary
```

## Configuration and API integration

The existing OpenAI integration is intentionally retained in `src/rag_projects/config.py`:

- `OPENAI_API_KEY` is read from the environment or `.env`.
- `CHAT_MODEL` selects the chat model.
- `EMBEDDING_MODEL` selects the embedding model.
- The Python modules call LangChain model and embedding clients directly.
- No REST API layer is introduced and no model integration is replaced with a mock service.

Never commit `.env` or real credentials. Use `.env.example` as the template.

## Running the project

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -e .
cp .env.example .env
# Add your own OpenAI key to .env

rag init-db
rag ingest data/sample_docs
rag ask "What is the API rate limit?"
rag eval
streamlit run app_pro.py
```

## Quality checks

```bash
ruff check .
ruff format --check .
pytest -q
```

Tests use fake LLM and embedding implementations, so the test suite is designed to run without a real API key or paid model calls.

## Important limitations

- Scanned PDFs need OCR before ingestion.
- Retrieval quality depends on chunking and embedding choices; use `rag eval` after changing them.
- FAISS local index loading uses pickle-backed metadata. Load only indexes you created or trust.
- SQL validation is defense in depth. Use a database account that has only the permissions it needs, ideally read-only.
- Resume assessments can be inaccurate or biased. They must not be used as automated hiring decisions.
