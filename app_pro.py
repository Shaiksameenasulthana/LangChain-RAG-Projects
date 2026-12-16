"""Enhanced Streamlit interface for the LangChain RAG portfolio project.

Run with: streamlit run app_pro.py
This UI calls the existing Python modules directly; it does not introduce API endpoints.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from rag_projects.config import MissingAPIKeyError, Settings, require_api_key

st.set_page_config(
    page_title="RAG Studio | LangChain Portfolio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px;}
    [data-testid="stMetric"] {background: rgba(120,120,120,.07); padding: 14px; border-radius: 12px;}
    .hero {padding: 1.5rem 1.7rem; border: 1px solid rgba(128,128,128,.25);
           border-radius: 16px; margin-bottom: 1.2rem;}
    .muted {opacity: .72;}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("🧠 RAG Studio")
    st.caption("LangChain portfolio workspace")
    page = st.radio(
        "Workspace",
        ["Overview", "Document Q&A", "Text-to-SQL", "Resume matching", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    settings = Settings()
    st.caption("Active configuration")
    st.code(f"Chat model: {settings.chat_model}\nEmbedding: {settings.embedding_model}", language="text")
    st.caption("Your API key is read from the environment / .env file.")

st.markdown(
    '<div class="hero"><h1>LangChain RAG Studio</h1>'
    '<p class="muted">A practical workspace for grounded document search, safe database Q&A, '
    'and human-reviewed resume matching.</p></div>',
    unsafe_allow_html=True,
)

if page == "Overview":
    st.subheader("Project at a glance")
    cols = st.columns(3)
    for col, metric, detail in zip(
        cols,
        ["Document RAG", "Text-to-SQL", "Resume matching"],
        ["FAISS + BM25 + citations", "Validated read-only query flow", "Semantic ranking + structured review"],
        strict=True,
    ):
        with col:
            st.metric(metric, "Available")
            st.caption(detail)
    st.subheader("How the system works")
    st.markdown(
        """
        1. **Ingest:** load PDF, TXT, or Markdown files and split them into overlapping chunks.
        2. **Index:** create embeddings and persist a FAISS vector index.
        3. **Retrieve:** combine semantic similarity with BM25 keyword search using reciprocal-rank fusion.
        4. **Generate:** answer from retrieved passages and show source references.
        5. **Evaluate:** measure hit-rate@k and MRR against a small gold-question set.
        """
    )
    st.info("Start in Document Q&A to upload a document and build your first searchable index.")
    a, b = st.columns(2)
    with a:
        st.markdown("**CLI quick start**")
        st.code("rag ingest data/sample_docs\nrag ask \"What is the API rate limit?\"")
    with b:
        st.markdown("**Run offline tests**")
        st.code("pip install -r requirements-dev.txt\npytest -q")

elif page == "Document Q&A":
    st.subheader("Document Q&A")
    st.write("Upload documents, build a persistent index, and ask questions with source references.")
    from rag_projects.document_qa import answer_question, build_index, load_index

    uploads = st.file_uploader(
        "Add source documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Files are processed for this indexing run. Avoid uploading confidential documents to hosted models.",
    )
    index_dir = st.text_input("Index directory", value=str(settings.vectorstore_dir))
    if st.button("Build / replace index", type="primary", disabled=not uploads):
        with tempfile.TemporaryDirectory(prefix="rag_upload_") as tmp:
            temp_dir = Path(tmp)
            for upload in uploads:
                safe_name = Path(upload.name).name
                (temp_dir / safe_name).write_bytes(upload.getvalue())
            with st.spinner("Loading, chunking, embedding, and saving the index..."):
                count = build_index(temp_dir, index_dir=index_dir)
        st.session_state["rag_index_dir"] = index_dir
        st.success(f"Index created successfully: {count} chunks.")
    question = st.text_area("Ask a question", placeholder="What does the handbook say about API rate limits?")
    top_k = st.slider("Number of retrieved passages", min_value=1, max_value=10, value=4)
    if st.button("Ask documents", type="primary", disabled=not question.strip()):
        try:
            active_index = st.session_state.get("rag_index_dir", index_dir)
            with st.spinner("Retrieving passages and generating a grounded answer..."):
                answer = answer_question(question.strip(), load_index(active_index), k=top_k)
            st.markdown("#### Answer")
            st.write(answer.text)
            st.markdown("#### Retrieved sources")
            for number, source in enumerate(answer.sources, start=1):
                page = f" · page {source['page']}" if source.get("page") else ""
                with st.expander(f"[{number}] {source['file']}{page}", expanded=number == 1):
                    st.write(source["snippet"])
        except (FileNotFoundError, ValueError) as exc:
            st.error(str(exc))

elif page == "Text-to-SQL":
    st.subheader("Natural-language database Q&A")
    st.write("The model proposes SQL; the application validates it before execution.")
    from rag_projects.sql_qa import UnsafeSQLError, ask_database

    st.caption(f"Database: `{settings.database_url}`")
    question = st.text_area("Ask about the database", placeholder="Which region has the highest average customer balance?")
    if st.button("Generate and run safe query", type="primary", disabled=not question.strip()):
        try:
            with st.spinner("Generating, validating, and executing a read-only query..."):
                result = ask_database(question.strip())
            st.markdown("#### Answer")
            st.write(result.answer)
            st.markdown("#### Validated SQL")
            st.code(result.sql, language="sql")
            st.markdown("#### Result rows")
            st.dataframe(
                [dict(zip(result.columns, row, strict=False)) for row in result.rows],
                use_container_width=True,
            )
            st.caption(f"{len(result.rows)} row(s) returned.")
        except (FileNotFoundError, UnsafeSQLError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    st.warning("Use a database account with read-only permissions. SQL validation is defense in depth, not a substitute for database permissions.")

elif page == "Resume matching":
    st.subheader("Resume search and job matching")
    st.write("Semantic retrieval and structured assessments for synthetic demo resumes.")
    from rag_projects.resume_search import ResumeIndex, match_candidates

    resume_dir = st.text_input("Resume directory", value="data/resumes")
    job = st.text_area("Job description", height=180, placeholder="Required skills, responsibilities, and experience...")
    top_n = st.slider("Candidates to shortlist", 1, 6, 3)
    if st.button("Find matching candidates", type="primary", disabled=not job.strip()):
        try:
            with st.spinner("Indexing resumes and assessing the shortlist..."):
                matches = match_candidates(ResumeIndex(resume_dir), job.strip(), top_n=top_n)
            if not matches:
                st.info("No matching resumes were found.")
            for position, match in enumerate(matches, start=1):
                assessment = match.assessment
                with st.expander(f"{position}. {assessment.name} · fit {assessment.fit_score}/100", expanded=position == 1):
                    st.caption(f"{match.file} · retrieval similarity: {match.similarity}")
                    left, right = st.columns(2)
                    with left:
                        st.markdown("**Evidence-backed strengths**")
                        for item in assessment.strengths:
                            st.write(f"• {item}")
                    with right:
                        st.markdown("**Potential gaps**")
                        for item in assessment.gaps:
                            st.write(f"• {item}")
                    st.markdown("**Skills found**")
                    st.write(", ".join(assessment.skills) or "No skills extracted.")
                    st.caption(f"Reported experience: {assessment.years_experience} years")
            st.warning("Decision support only. Review source resumes and apply consistent, job-related criteria. Do not use model scores as automatic hiring decisions.")
        except (FileNotFoundError, ValueError, KeyError) as exc:
            st.error(str(exc))

elif page == "About":
    st.subheader("About this portfolio project")
    st.markdown(
        """
        **Core technologies**
        - Python, LangChain LCEL, Pydantic
        - OpenAI chat and embedding integrations
        - FAISS dense vector search and BM25 keyword retrieval
        - SQLAlchemy and SQLite
        - Streamlit, pytest, Ruff, GitHub Actions

        **Engineering practices**
        - Secrets are loaded from environment variables / `.env`, not hard-coded.
        - Ingestion and querying are separate operations.
        - Retrieval evaluation is deterministic and does not require an LLM call.
        - Generated SQL is validated and row-limited; SQLite files are opened read-only.
        - Resume matching is explicitly human-reviewed decision support.
        """
    )
    st.code("rag init-db\nrag ingest data/sample_docs\nrag eval\nstreamlit run app_pro.py")
    try:
        require_api_key()
        st.success("OpenAI API key detected.")
    except MissingAPIKeyError as exc:
        st.warning(str(exc))
