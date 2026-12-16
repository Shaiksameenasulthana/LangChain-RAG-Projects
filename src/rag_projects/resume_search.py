"""Resume search and job matching.

Replaces the original `04_document_search` notebook. Instead of free-form prompts over
retrieved chunks, it:

1. Embeds resume chunks in an in-memory vector store.
2. Ranks resumes against a job description by their best-matching chunk.
3. Asks the LLM for a *structured* assessment (skills, years of experience, fit score,
   strengths, gaps) of each shortlisted candidate.

This is decision *support* for a human reviewer, not an automated hiring decision. Models can
reflect bias, so keep a person in the loop. The bundled resumes are synthetic.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, Field

from .config import Settings, get_embeddings, get_llm
from .document_qa import load_documents, split_documents


class Assessment(BaseModel):
    """Structured evaluation of one resume against one job description."""

    name: str = Field(description="Candidate's full name, or 'Unknown'")
    skills: list[str] = Field(description="Relevant technical skills found in the resume")
    years_experience: float = Field(description="Total years of professional experience")
    fit_score: int = Field(ge=0, le=100, description="Fit for the job, 0-100")
    strengths: list[str]
    gaps: list[str] = Field(description="Requirements from the job the resume does not show")


class InterviewQuestions(BaseModel):
    questions: list[str]


@dataclass
class Match:
    file: str
    similarity: float
    assessment: Assessment | None = None


class ResumeIndex:
    """Holds resume chunks (for search) and full texts (for assessment)."""

    def __init__(self, resumes_dir: str | Path, embeddings=None):
        raw = load_documents(resumes_dir)
        self.texts: dict[str, str] = defaultdict(str)
        for doc in raw:
            self.texts[Path(doc.metadata["source"]).name] += doc.page_content + "\n"
        chunks = split_documents(raw, Settings().chunk_size, Settings().chunk_overlap)
        self.store = InMemoryVectorStore.from_documents(chunks, embeddings or get_embeddings())

    def search(self, query: str, k: int = 4) -> list[Document]:
        """Plain semantic search over resume chunks."""
        return self.store.similarity_search(query, k=k)

    def rank(self, job_description: str, top_n: int = 3) -> list[Match]:
        """Rank resumes by the similarity of their best chunk to the job description."""
        scored = self.store.similarity_search_with_score(job_description, k=max(50, top_n * 10))
        best: dict[str, float] = {}
        for doc, score in scored:
            name = Path(doc.metadata["source"]).name
            best[name] = max(best.get(name, float("-inf")), float(score))
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
        return [Match(file=name, similarity=round(score, 4)) for name, score in ranked]


_ASSESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful recruiting assistant. Compare the resume to the job description. "
            "Use only facts present in the resume. Judge on skills and experience only, never on "
            "name, gender, age, nationality or other protected traits.",
        ),
        ("human", "JOB DESCRIPTION:\n{job}\n\nRESUME:\n{resume}"),
    ]
)

_QUESTIONS_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Write {n} targeted interview questions for the role, based on the resume."),
        ("human", "ROLE: {role}\n\nRESUME:\n{resume}"),
    ]
)


def assess(job_description: str, resume_text: str, llm=None) -> Assessment:
    llm = llm or get_llm()
    chain = _ASSESS_PROMPT | llm.with_structured_output(Assessment)
    return chain.invoke({"job": job_description, "resume": resume_text})


def match_candidates(index: ResumeIndex, job_description: str, top_n: int = 3, llm=None) -> list[Match]:
    """Rank resumes, then attach an LLM assessment to each shortlisted one."""
    llm = llm or get_llm()
    matches = index.rank(job_description, top_n=top_n)
    for match in matches:
        match.assessment = assess(job_description, index.texts[match.file], llm)
    matches.sort(key=lambda m: m.assessment.fit_score if m.assessment else 0, reverse=True)
    return matches


def interview_questions(index: ResumeIndex, resume_file: str, role: str, n: int = 5, llm=None) -> list[str]:
    if resume_file not in index.texts:
        raise KeyError(f"Unknown resume '{resume_file}'. Available: {sorted(index.texts)}")
    llm = llm or get_llm()
    chain = _QUESTIONS_PROMPT | llm.with_structured_output(InterviewQuestions)
    result = chain.invoke({"n": n, "role": role, "resume": index.texts[resume_file]})
    return result.questions
