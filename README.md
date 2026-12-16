# LangChain RAG Studio

A portfolio-ready Python project that demonstrates document retrieval and question answering, SQL analytics, resume search, and LangChain fundamentals. It includes two execution paths:

- **Offline Demo** — works without an OpenAI API key. It uses local keyword matching, extractive document passages, SQLite reports, and transparent resume keyword-overlap scores.
- **Original LangChain + OpenAI workflows** — the original model-backed code is retained for users who later configure an OpenAI API key. These workflows use LangChain, OpenAI chat/embedding integrations, FAISS, BM25, Pydantic structured output, and SQLAlchemy.

The offline path is not presented as equivalent to generative AI. It is deliberately deterministic and clearly identifies its limitations. The original API-related source code has not been removed or replaced.

---

## Contents

1. [Project goals](#project-goals)
2. [Features at a glance](#features-at-a-glance)
3. [Application modules](#application-modules)
4. [Execution modes](#execution-modes)
5. [Technology stack](#technology-stack)
6. [Architecture and workflows](#architecture-and-workflows)
7. [Project structure](#project-structure)
8. [Requirements](#requirements)
9. [Installation](#installation)
10. [Run the Streamlit application](#run-the-streamlit-application)
11. [Using each module](#using-each-module)
12. [Original API-backed workflows](#original-api-backed-workflows)
13. [Command-line interface](#command-line-interface)
14. [Configuration and environment variables](#configuration-and-environment-variables)
15. [Tests and code quality](#tests-and-code-quality)
16. [Sample data](#sample-data)
17. [Security and responsible-use notes](#security-and-responsible-use-notes)
18. [Known limitations](#known-limitations)
19. [Troubleshooting](#troubleshooting)
20. [Possible future enhancements](#possible-future-enhancements)

---

## Project goals

This project brings several practical LangChain and retrieval use cases together in one Python repository. It is intended to demonstrate:

- Loading and processing documents in common formats.
- Splitting long documents into smaller chunks for retrieval.
- Combining semantic retrieval and keyword retrieval.
- Grounding answers in retrieved source passages.
- Translating natural-language questions into read-only SQL in the original API workflow.
- Comparing resumes with a job description while keeping a human reviewer in control.
- Measuring retrieval performance with a small labelled evaluation set.
- Separating a no-key local demonstration from optional model-backed functionality.
- Organizing reusable application logic into Python modules, with a Streamlit user interface and automated tests.

## Features at a glance

| Area | Offline Demo (no API key) | Original LangChain + OpenAI |
|---|---|---|
| Document Q&A | Keyword-ranked, extractive passages from PDF, TXT, and Markdown files | Embeddings, FAISS semantic retrieval, BM25 keyword retrieval, reciprocal-rank fusion, LLM answer, source metadata |
| SQL analytics | A small allow-listed collection of read-only SQLite reports | LLM-generated structured SQL, validation, bounded result set, read-only SQLite connection, LLM summary |
| Resume search | Keyword-overlap score, matched terms, and terms not found | Semantic retrieval and structured LLM assessment |
| LangChain basics | Local explanatory placeholder; no model generation | LCEL prompt/model/parser chain, streaming, structured output, and list parsing |
| Retrieval evaluation | Not exposed as an offline Streamlit feature | Hit-rate@k and mean reciprocal rank (MRR@k) for the FAISS/BM25 retriever |
| API key | Not required | Required for OpenAI model and embedding calls |

**Important:** Offline mode does not call an OpenAI endpoint and does not require an OpenAI API key. Installing Python packages may still require an internet connection unless the dependencies are already available locally.

## Application modules

### 1. Document Q&A — Retrieval-Augmented Generation (RAG)

**Purpose:** Search user-provided documents and return relevant passages with source information.

**Supported input formats:**

- PDF (`.pdf`) — text is extracted from each page.
- Plain text (`.txt`).
- Markdown (`.md`).

**Offline workflow:**

1. The user selects the bundled sample handbook or uploads documents.
2. The application loads document text locally.
3. Text is split into chunks using the configured chunk size and overlap.
4. The question and chunks are tokenized.
5. Chunks are ranked by local keyword overlap.
6. The best matching passages are shown as verbatim extracts.
7. Source filenames and PDF page numbers are displayed where available.

The offline implementation is extractive: it returns source passages rather than asking a language model to write a new answer. If no matching passage is found, it reports that it could not find the information in the supplied documents.

**Original API-backed workflow:**

1. Documents are loaded using the document loader in `document_qa.py`.
2. `RecursiveCharacterTextSplitter` creates chunks (default: 1,000 characters with 200 characters of overlap).
3. OpenAI embeddings are generated.
4. A FAISS vector index is created and saved locally.
5. At question time, semantic search and BM25 keyword search retrieve candidate chunks.
6. Reciprocal Rank Fusion (RRF) combines the ranked results.
7. A LangChain prompt passes numbered passages to the chat model.
8. The answer is constrained to the retrieved context and source metadata is returned.

**Key implementation:** `src/rag_projects/document_qa.py` and `src/rag_projects/offline.py`.

### 2. SQL Analytics — Natural language to database questions

**Purpose:** Let a user explore a sample customer and loan-applicant database.

The sample SQLite database contains two tables:

- `customers`: customer ID, name, surname, gender, age, region, job classification, join date, and balance.
- `loan_applicants`: applicant ID, income, age, experience, marital status, home and car ownership, profession, state, current job years, and risk flag.

The sample database is generated from seeded synthetic data. It is not a real customer database.

**Offline workflow:**

- The app maps a small set of supported question patterns to predefined SQL reports.
- The SQL is read-only and runs against the local SQLite database.
- The generated SQL and returned rows are displayed.
- It does not use an LLM to interpret arbitrary questions or generate arbitrary SQL.

Supported report topics include:

- Average customer balance grouped by region.
- Total customer count.
- High-risk loan applicants grouped by state.
- Average applicant income grouped by state.
- Customer counts grouped by job classification.

Example questions:

- “Which region has the highest average balance?”
- “How many customers are there?”
- “Show high-risk applicants by state.”
- “What is the average income by state?”
- “Show customers by job classification.”

**Original API-backed workflow:**

`src/rag_projects/sql_qa.py` uses the configured chat model to produce a structured `SQLQuery`. The query is checked to allow a single `SELECT`/`WITH` statement, reject common write/DDL operations, and enforce a row limit. SQLite database files are opened read-only. A database error can be fed back for one correction attempt before the rows are summarized by the model.

The validator is a defence-in-depth measure, not a substitute for database permissions. Use a database account with only the permissions it needs.

**Key implementation:** `src/rag_projects/sql_qa.py`, `src/rag_projects/sample_data.py`, and `src/rag_projects/offline.py`.

### 3. Resume Search and Job Matching

**Purpose:** Find which sample resumes contain terms relevant to a job description.

**Offline workflow:**

1. The user enters a job description or a list of required skills.
2. The application reads the bundled `.txt` resumes.
3. It tokenizes the job description and each resume.
4. It calculates keyword overlap.
5. It displays the score, matched terms, and terms not found.

The offline score is a simple keyword-overlap indicator. It is not a measure of a person's ability, and it is not an automated hiring recommendation.

**Original API-backed workflow:**

- Resume documents are loaded and split into chunks.
- Chunks are indexed in an in-memory vector store using the configured embeddings.
- Resumes are ranked against the job description.
- The model returns a structured assessment containing skills, estimated experience, fit score, strengths, and gaps.
- Interview questions can be generated for a selected resume and role.

The original prompt instructs the model to focus on job-related evidence and not use protected characteristics. Human review is still required.

**Key implementation:** `src/rag_projects/resume_search.py` and `src/rag_projects/offline.py`.

### 4. LangChain Fundamentals

The original `basics.py` module demonstrates core LangChain patterns:

- `ChatPromptTemplate` for system and human messages.
- LCEL composition using the pipe (`|`) operator.
- `StrOutputParser` for text output.
- Streaming model output.
- Pydantic structured output for skills and sentiment.
- `CommaSeparatedListOutputParser` for list responses.

The Streamlit Offline Demo displays a local placeholder message in this tab. It does not generate an AI explanation. The original model-backed demonstrations remain in `src/rag_projects/basics.py`.

### 5. Retrieval Evaluation

`src/rag_projects/evaluate.py` evaluates retrieval quality against `data/eval/gold_questions.json`.

It reports:

- **Hit-rate@k:** the fraction of evaluation questions for which a relevant passage appears in the first `k` retrieved results.
- **MRR@k:** the mean reciprocal rank of the first relevant passage.

This measures retrieval, not whether a generated answer is factually correct. It is intended for the original indexed retrieval pipeline and does not require an LLM call once an index and gold set are available.

---

## Execution modes

The Streamlit app starts in **Offline demo (no API key)** mode.

### Offline Demo

Choose this mode when you do not have an API key or simply want to try the interface locally.

- No OpenAI key is needed.
- No OpenAI model or embedding calls are made.
- Document search uses local keyword matching and extractive passages.
- SQL uses predefined read-only reports on local SQLite data.
- Resume search uses keyword overlap.
- The LangChain Basics tab shows a placeholder rather than model-generated content.

### Original LangChain + OpenAI

Choose this mode only after configuring a valid OpenAI API key and installing the project dependencies.

- Existing API-related code is retained in the original modules.
- Chat model and embedding calls are made through LangChain's OpenAI integrations.
- The application may incur API charges according to the selected model and usage.
- A valid key does not guarantee access to every model; model availability depends on the OpenAI account and configuration.

The two modes are intentionally distinct. Offline logic does not impersonate an API response, and the original API implementations have not been deleted.

---

## Technology stack

| Technology | Role in this repository |
|---|---|
| Python | Main programming language |
| Streamlit | Browser-based user interface |
| LangChain Core | Prompt templates, LCEL, parsers, and document abstractions |
| LangChain OpenAI | OpenAI chat and embedding integrations |
| LangChain Community | FAISS vector-store integration |
| FAISS | Local vector similarity search |
| BM25 (`rank-bm25`) | Keyword-based document ranking |
| LangChain Text Splitters | Recursive document chunking |
| pypdf | PDF text extraction |
| SQLAlchemy | Database engine and SQL execution in the original SQL workflow |
| SQLite | Local sample database |
| Pydantic | Structured model outputs and data validation |
| python-dotenv | Load local environment configuration |
| pytest | Automated tests |
| Ruff | Linting and formatting |
| GitHub Actions | Continuous integration workflow |

## Architecture and workflows

### Offline document search

```text
PDF / TXT / MD files
        |
        v
Local document loading
        |
        v
Text splitting into chunks
        |
        v
Question tokenization + chunk tokenization
        |
        v
Keyword-overlap ranking
        |
        v
Top matching verbatim passages
        |
        v
Filename / page source information
```

### Original API-backed RAG

```text
PDF / TXT / MD files
        |
        v
Document loading and chunking
        |
        v
OpenAI embedding model
        |
        v
FAISS vector index
        |
Question +------------------------------+
        |                               |
        v                               v
Semantic retrieval                 BM25 retrieval
        |                               |
        +---------------+---------------+
                        |
                        v
             Reciprocal Rank Fusion
                        |
                        v
             Numbered context passages
                        |
                        v
                 Chat model (LLM)
                        |
                        v
              Answer with source data
```

### Offline SQL reports

```text
Question from user
        |
        v
Match a supported report pattern
        |
        +---- no match ----> Explain supported question examples
        |
        v
Predefined read-only SQL
        |
        v
Local synthetic SQLite database
        |
        v
Display SQL + rows + report description
```

### Original text-to-SQL

```text
Natural-language question
        |
        v
Database schema + sample rows
        |
        v
LLM structured SQL proposal
        |
        v
SQL safety validation and row limit
        |
        +---- unsafe query ----> Reject
        |
        v
Read-only database connection
        |
        v
Result rows
        |
        v
LLM summary grounded in returned rows
```

---

## Project structure

```text
langchain-rag-projects/
├── app.py                         # Streamlit app; offline mode and optional API mode
├── app_pro.py                      # Additional Streamlit interface from the upgraded bundle
├── README.md                       # Project documentation
├── LICENSE                         # MIT license
├── Makefile                        # Common development commands
├── pyproject.toml                  # Package metadata and tool configuration
├── requirements.txt                # Runtime / LangChain dependencies
├── requirements-dev.txt            # Runtime dependencies + test/UI tooling
├── .env.example                    # Environment-variable template (no real secrets)
├── .gitignore                      # Files excluded from version control
├── .streamlit/
│   └── config.toml                 # Streamlit theme and server configuration
├── .github/
│   └── workflows/
│       └── ci.yml                  # GitHub Actions checks
├── docs/
│   └── ARCHITECTURE.md             # Architecture and engineering notes
├── scripts/
│   └── project_check.py            # Project preflight / structure checker
├── src/
│   └── rag_projects/
│       ├── __init__.py
│       ├── config.py               # Settings, environment variables, API-key guard
│       ├── basics.py               # LangChain fundamentals and LCEL examples
│       ├── document_qa.py          # Document ingestion, FAISS/BM25, RAG answers
│       ├── sql_qa.py               # Structured text-to-SQL and SQL safety
│       ├── resume_search.py        # Semantic resume search and structured assessment
│       ├── evaluate.py             # Retrieval hit-rate and MRR evaluation
│       ├── sample_data.py          # Synthetic SQLite database generator
│       ├── offline.py              # No-key local demo implementations
│       └── cli.py                  # `rag` command-line interface
├── data/
│   ├── sample_docs/
│   │   └── northwind_support_handbook.md
│   ├── docs/                       # Place your own source documents here
│   ├── resumes/                    # Synthetic example resumes
│   └── eval/
│       └── gold_questions.json      # Questions and expected retrieval keywords
└── tests/
    ├── conftest.py
    ├── test_basics_and_cli.py
    ├── test_document_qa.py
    ├── test_sql_qa.py
    └── test_resume_search.py
```

`app_pro.py` and the architecture/preflight files are part of the upgraded bundle. The main no-key workflow described in this README is launched with `app.py`.

## Requirements

- Python 3.10 or newer.
- pip.
- Windows, macOS, or Linux.
- Internet access during dependency installation unless all required packages are already cached or available locally.
- An OpenAI API key is **not required** for the Offline Demo.
- A valid OpenAI API key is required only for the original OpenAI-backed model and embedding workflows.

The supplied requirements files include the original LangChain/OpenAI packages so that the retained API workflows remain available. Offline mode does not invoke those API integrations, but the current application imports some LangChain document-processing modules, so install the project's declared dependencies before launching the app.

## Installation

Open a terminal in the extracted project directory.

### Windows — Command Prompt

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
```

### Windows — PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
```

If PowerShell blocks activation, either use Command Prompt or adjust the PowerShell execution policy for your user according to your organization's security policy.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
```

No `.env` file or API key is needed for the Offline Demo.

## Run the Streamlit application

From the project root, with the virtual environment activated:

```bash
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open that address in your browser.

In the left sidebar, keep **Offline demo (no API key)** selected. This is the default mode.

To stop the application, focus the terminal and press `Ctrl+C`.

## Using each module

### Document Q&A

1. Open the **Document Q&A** tab.
2. Choose **Bundled sample handbook** to try the included fictional handbook, or choose **Uploaded documents**.
3. If uploading, select one or more PDF, TXT, or Markdown files.
4. Enter a question.
5. Click **Search documents**.
6. Review the extracted passages and source filename/page information.

Try questions about the included support handbook, such as:

- “What is the refund period?”
- “What is the API rate limit?”
- “How do I escalate a ticket?”

The offline search is based on word overlap. It may miss relevant passages when a question uses very different wording from the source text.

### SQL Analytics

1. Open the **SQL Analytics** tab.
2. Enter a question about one of the supported report topics.
3. Click **Run SQL report**.
4. Review the report description, SQL statement, and returned rows.

Try:

- “Which region has the highest average balance?”
- “How many customers are there?”
- “Show high-risk applicants by state.”
- “What is the average income by state?”
- “Show customers by job classification.”

The offline mode only supports the report patterns implemented in `query_database_offline`. It does not translate every possible natural-language question into SQL.

### Resume Search

1. Open the **Resume Search** tab.
2. Enter a job description or required skills, for example: `Python, SQL, data analysis, Power BI`.
3. Click **Find matching resumes**.
4. Review each resume's keyword-overlap score, matched terms, and terms not found.
5. Open the original resume text before drawing conclusions.

The bundled resumes are synthetic examples. Keyword overlap can miss synonyms and context, and it must not be used as an automatic hiring decision.

### LangChain Fundamentals

Open **LangChain Basics** and enter a topic. In Offline Demo mode the application returns a local placeholder note. To run the actual prompt/model examples, configure the API mode as described below.

## Original API-backed workflows

The original LangChain/OpenAI source code remains in the repository. It has not been converted into REST API endpoints, and the OpenAI calls have not been replaced with dummy API responses.

To enable these features:

1. Create an OpenAI API key through your OpenAI account.
2. Copy `.env.example` to `.env` in the project root.
3. Add the key to `.env`.
4. Keep `.env` private and never commit it.
5. Select **Original LangChain + OpenAI** in the Streamlit sidebar.

Example `.env` values:

```dotenv
OPENAI_API_KEY=replace_with_your_own_key
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
VECTORSTORE_DIR=vectorstore/db_faiss
DATABASE_URL=sqlite:///data/bank.db
```

The key is read by `src/rag_projects/config.py`. `get_llm()` creates a LangChain `ChatOpenAI` client, and `get_embeddings()` creates an `OpenAIEmbeddings` client. Both require `OPENAI_API_KEY`.

The API-backed Python functions can also be used directly:

- `rag_projects.basics.explain(...)`
- `rag_projects.basics.stream_explain(...)`
- `rag_projects.basics.skills_for_role(...)`
- `rag_projects.basics.classify_sentiment(...)`
- `rag_projects.basics.list_items(...)`
- `rag_projects.document_qa.build_index(...)`
- `rag_projects.document_qa.load_index(...)`
- `rag_projects.document_qa.answer_question(...)`
- `rag_projects.sql_qa.ask_database(...)`
- `rag_projects.resume_search.match_candidates(...)`
- `rag_projects.resume_search.interview_questions(...)`
- `rag_projects.evaluate.evaluate_retrieval(...)`

These are Python module functions, not HTTP endpoints.

## Command-line interface

The package defines a `rag` command in `pyproject.toml`. After `pip install -e .`, use:

```bash
rag --help
```

Available commands include:

```bash
rag basics --topic "photosynthesis" --role "Data Engineer"
rag init-db
rag ingest data/sample_docs
rag ask "What is the API rate limit?"
rag sql "Which region has the highest average balance?"
rag resumes "Data analyst with SQL, Power BI and Python experience" --top 3
rag eval
```

**CLI mode note:** These commands call the original LangChain/OpenAI workflows (except `rag init-db`). They require a configured API key where the invoked workflow uses a chat model or embeddings. The no-key Streamlit demo is launched separately with `streamlit run app.py`; it does not currently provide an equivalent offline `rag` CLI command.

## Configuration and environment variables

| Variable | Purpose | Default |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI credential for original model/embedding workflows | Not set |
| `CHAT_MODEL` | Chat model name used by `ChatOpenAI` | `gpt-4o-mini` |
| `EMBEDDING_MODEL` | Embedding model name used by `OpenAIEmbeddings` | `text-embedding-3-small` |
| `VECTORSTORE_DIR` | Local directory used to save/load the FAISS index | `vectorstore/db_faiss` |
| `DATABASE_URL` | SQLAlchemy database URL for the original SQL workflow | `sqlite:///data/bank.db` |

The project loads `.env` through `python-dotenv`. Do not add actual credentials to source files, screenshots, public repositories, or issue reports.

## Tests and code quality

Install development dependencies (already included by `requirements-dev.txt`) and run:

```bash
pytest -q
```

Run Ruff lint checks:

```bash
ruff check .
```

Check formatting:

```bash
ruff format --check .
```

The repository includes tests for basics/CLI, document Q&A, SQL Q&A, and resume search. The original project is designed to use fake model/embedding objects in tests where appropriate, so tests should not require a paid model call. Actual test results depend on the local Python environment and installed dependency versions.

A preflight checker is also included:

```bash
python scripts/project_check.py
```

The GitHub Actions workflow under `.github/workflows/ci.yml` provides automated checks when the repository is configured and pushed to GitHub.

## Sample data

### Support handbook

`data/sample_docs/northwind_support_handbook.md` is a fictional support handbook for demonstrating document search. It is not a real company's policy document.

### Resumes

`data/resumes/` contains synthetic sample resume text files. They are included only to demonstrate search and matching behavior.

### Evaluation set

`data/eval/gold_questions.json` contains evaluation questions and expected keywords. The evaluator checks whether a passage containing the expected keyword appears within the top-k retrieved results.

### SQLite database

The sample database is generated by `src/rag_projects/sample_data.py` with seeded random data. The generator creates `customers` and `loan_applicants` tables. Running `rag init-db` recreates the configured database file and overwrites an existing file at the selected path; back up any database you need before running it.

## Security and responsible-use notes

- Never commit `.env`, API keys, passwords, or private customer data.
- Use synthetic or appropriately anonymized data for demonstrations.
- The original SQL workflow validates generated SQL and opens SQLite in read-only mode, but validation alone is not a complete security boundary. Use database-level least-privilege permissions.
- The SQL sample database contains synthetic records. Do not interpret them as real financial or customer insights.
- Resume matching is decision support only. Do not make hiring decisions from a keyword score or model-generated fit score. Human review and consistent job-related criteria are required.
- FAISS index loading uses pickle-backed metadata in the original implementation. Only load indexes you created or otherwise trust.
- Uploaded documents are processed by the local app in its runtime. In the original API-backed workflow, document content used for embedding or generation may be sent to the configured model provider. Review your data-handling requirements before using confidential documents.

## Known limitations

- Offline document search is lexical, not semantic. Synonyms, paraphrases, and misspellings may reduce retrieval quality.
- Offline document results are excerpts, not LLM-generated summaries.
- Scanned/image-only PDFs may not contain extractable text. OCR is not included.
- Offline SQL supports only the fixed report patterns listed above.
- Offline resume scores use keyword overlap and do not understand skill proficiency, seniority, or context.
- Offline LangChain Basics is a placeholder, not a local language model.
- The original API-backed workflows require a valid API key, model access, and network connectivity.
- Retrieval evaluation measures retrieval relevance only; it does not evaluate answer faithfulness or completeness.
- The app's local sample database is created on first use by the offline SQL demo if it does not already exist.

## Troubleshooting

### `streamlit` is not recognized

Activate the virtual environment and reinstall development dependencies:

```bash
pip install -r requirements-dev.txt
```

Then run:

```bash
python -m streamlit run app.py
```

### `ModuleNotFoundError: rag_projects`

Install the package from the project root:

```bash
pip install -e .
```

### App says no documents were found

For uploaded-document search, upload at least one supported PDF, TXT, or Markdown file. For sample mode, confirm that `data/sample_docs/northwind_support_handbook.md` exists.

### PDF search returns no useful text

The PDF may be scanned or image-only. OCR is not included; use a text-based PDF or OCR the document before uploading it.

### Original mode reports a missing API key

This is expected if no key is configured. Switch back to **Offline demo (no API key)** or configure `OPENAI_API_KEY` in `.env` for original API-backed features.

### SQL report does not understand my question

Offline SQL supports only the report patterns listed in the SQL Analytics section. Try one of the example questions. Arbitrary natural-language-to-SQL generation belongs to the original API-backed workflow.

### Dependency installation fails

Check your Python version (`python --version`), activate the correct virtual environment, and ensure pip can access the package index. If working without internet, install from a pre-populated local wheel cache or an environment where the dependencies are already installed.

## Possible future enhancements

These are possible next steps, not features claimed to be implemented:

- Add a local embedding model and local vector store for semantic retrieval without a hosted API.
- Add a local LLM runtime option for generated answers without a hosted API.
- Add a configurable reranker after hybrid retrieval.
- Add answer-faithfulness and citation-coverage evaluation.
- Add conversation history for follow-up questions.
- Add broader SQL report coverage with a stricter query parser and database-level permissions.
- Add document metadata filters and better upload management.
- Add Docker packaging and deployment instructions.
- Add screenshots, a demo video, and a hosted portfolio demonstration.

## License

This project includes an MIT license. See [`LICENSE`](LICENSE) for the license text.
