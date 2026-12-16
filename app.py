"""Streamlit interface with API-free local demo mode and optional original API mode."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from rag_projects.config import PROJECT_ROOT, Settings
from rag_projects.offline import answer_documents, match_resumes_offline, offline_basics, query_database_offline

st.set_page_config(page_title="LangChain RAG Studio", page_icon="🔎", layout="wide")
st.title("🔎 LangChain RAG Studio")
st.caption("Document retrieval · SQL analytics · Resume search · LangChain fundamentals")

api_available = bool(os.getenv("OPENAI_API_KEY", "").strip())
mode = st.sidebar.radio("Execution mode", ["Offline demo (no API key)", "Original LangChain + OpenAI"], index=0,
                        help="Offline mode uses local keyword retrieval and fixed SQL reports. API mode runs the original LLM workflows.")
if mode.startswith("Original") and not api_available:
    st.sidebar.warning("OPENAI_API_KEY is not configured. Choose Offline demo or add your key to .env.")
    st.info("You can use the complete local demo without an API key. The original API-based source code is still preserved.")
    st.stop()

if mode.startswith("Offline"):
    st.success("Offline mode active — no API key or network calls are used.")

tabs = st.tabs(["📄 Document Q&A", "🗄️ SQL Analytics", "👥 Resume Search", "🧠 LangChain Basics", "ℹ️ About"])

with tabs[0]:
    st.subheader("Document Q&A")
    st.write("Upload PDF, TXT or Markdown documents. Offline mode ranks passages using local keyword overlap and shows source references.")
    uploads = st.file_uploader("Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True, key="doc_uploads")
    default_sample = PROJECT_ROOT / "data" / "sample_docs"
    source_choice = st.radio("Document source", ["Bundled sample handbook", "Uploaded documents"], horizontal=True)
    question = st.text_input("Ask a question", placeholder="What is the refund period?", key="offline_doc_question")
    if st.button("Search documents", type="primary", disabled=not question):
        try:
            if source_choice == "Uploaded documents":
                if not uploads:
                    st.warning("Upload at least one document first.")
                else:
                    with tempfile.TemporaryDirectory() as tmp:
                        for up in uploads:
                            (Path(tmp) / Path(up.name).name).write_bytes(up.getvalue())
                        result = answer_documents(question, tmp)
                        st.markdown(result.text)
                        for src in result.sources:
                            st.caption(f"Source: {src['file']}" + (f" · page {src['page']}" if src['page'] else ""))
            else:
                result = answer_documents(question, default_sample)
                st.markdown(result.text)
                for src in result.sources:
                    st.caption(f"Source: {src['file']}" + (f" · page {src['page']}" if src['page'] else ""))
        except Exception as exc:
            st.error(f"Could not search documents: {exc}")
    if mode.startswith("Original"):
        st.divider()
        st.caption("Original API-backed RAG workflow")
        if st.button("Run original OpenAI RAG for bundled handbook"):
            from rag_projects.document_qa import answer_question, build_index, load_index
            try:
                build_index(default_sample)
                st.write(answer_question(question or "What is this handbook about?", load_index()).text)
            except Exception as exc:
                st.error(str(exc))

with tabs[1]:
    st.subheader("SQL Analytics")
    st.write("Uses a local synthetic SQLite database and a read-only allow-list of reports. No LLM is needed in offline mode.")
    sql_q = st.text_input("Ask about the sample database", placeholder="Which region has the highest average balance?", key="sql_question")
    if st.button("Run SQL report", type="primary", disabled=not sql_q):
        try:
            result = query_database_offline(sql_q)
            st.info(result.answer)
            st.code(result.sql, language="sql")
            if result.rows:
                st.dataframe([dict(zip(result.columns, row, strict=False)) for row in result.rows], use_container_width=True)
            else:
                st.caption("No report matched this question.")
        except Exception as exc:
            st.error(str(exc))
    st.caption("Try: average balance by region · customer count · high-risk applicants by state · average income by state · customers by job classification")
    if mode.startswith("Original"):
        st.caption("The original LLM-to-SQL workflow remains available in rag_projects.sql_qa.ask_database().")

with tabs[2]:
    st.subheader("Resume Search")
    st.warning("This is a transparent keyword-overlap demo, not an automated hiring decision. Review source resumes and assess candidates fairly.")
    job = st.text_area("Job description / required skills", placeholder="Python, SQL, data analysis, Power BI, communication")
    if st.button("Find matching resumes", type="primary", disabled=not job):
        try:
            matches = match_resumes_offline(job)
            for m in matches:
                with st.container(border=True):
                    st.subheader(m.name)
                    st.progress(m.score / 100, text=f"Keyword overlap: {m.score}%")
                    st.write("**Matched terms:** " + (", ".join(m.matched_skills) or "None"))
                    st.write("**Terms not found:** " + (", ".join(m.missing_terms) or "None"))
                    st.caption(m.file + " · " + m.summary)
        except Exception as exc:
            st.error(str(exc))
    if mode.startswith("Original"):
        st.caption("Original embedding + structured LLM assessment remains in rag_projects.resume_search.")

with tabs[3]:
    st.subheader("LangChain Fundamentals")
    topic = st.text_input("Topic", "Retrieval-Augmented Generation")
    role = st.selectbox("Explain as", ["Beginner", "Developer", "Data Engineer", "Interviewer"])
    if st.button("Explain topic"):
        if mode.startswith("Offline"):
            st.write(offline_basics(topic, role))
        else:
            from rag_projects.basics import explain
            try:
                st.write(explain(topic, role=role))
            except Exception as exc:
                st.error(str(exc))

with tabs[4]:
    st.subheader("Project modes")
    st.markdown("""
    - **Offline demo:** runs without an API key. Document Q&A uses extractive keyword retrieval; SQL uses predefined read-only reports; resume search uses transparent keyword overlap.
    - **Original API mode:** retains the existing LangChain + OpenAI code for model-generated answers, embeddings, structured output and semantic retrieval.
    - Offline results are demonstrations, not equivalent to LLM-generated answers. No API calls are silently substituted.
    """)
    st.code("streamlit run app.py", language="bash")
    st.caption(f"Project database: {Settings().database_url}")
