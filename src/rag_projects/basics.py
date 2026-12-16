"""LangChain fundamentals: prompt templates, LCEL chains, streaming and structured output.

Replaces the original `01_langchain_basics` notebooks. Instead of parsing free text with
`SimpleJsonOutputParser`, structured output is requested through Pydantic schemas.
"""

from __future__ import annotations

from collections.abc import Iterator

from langchain_core.output_parsers import CommaSeparatedListOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .config import get_llm


class SkillList(BaseModel):
    """Skills required for a job role."""

    role: str
    skills: list[str] = Field(description="Most important skills, most important first")


class Sentiment(BaseModel):
    """Sentiment classification with a short justification."""

    label: str = Field(description="One of: positive, negative, neutral")
    reason: str


def explain(topic: str, role: str = "teacher", sentences: int = 3, llm=None) -> str:
    """Prompt template -> model -> string parser (an LCEL chain)."""
    llm = llm or get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a {role}. Answer in exactly {sentences} sentences."),
            ("human", "Explain {topic}."),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"role": role, "sentences": sentences, "topic": topic})


def stream_explain(topic: str, llm=None) -> Iterator[str]:
    """Yield the answer token-by-token."""
    llm = llm or get_llm()
    prompt = ChatPromptTemplate.from_messages([("human", "Explain {topic} briefly.")])
    yield from (prompt | llm | StrOutputParser()).stream({"topic": topic})


def skills_for_role(role: str, llm=None) -> SkillList:
    """Structured output: the model must return a valid `SkillList`."""
    llm = llm or get_llm()
    structured = llm.with_structured_output(SkillList)
    return structured.invoke(f"List the 8 most important skills for a {role}.")


def classify_sentiment(text: str, llm=None) -> Sentiment:
    llm = llm or get_llm()
    return llm.with_structured_output(Sentiment).invoke(
        f"Classify the sentiment of this text and explain briefly:\n\n{text}"
    )


def list_items(subject: str, n: int = 5, llm=None) -> list[str]:
    """Comma-separated list parsing."""
    llm = llm or get_llm()
    parser = CommaSeparatedListOutputParser()
    prompt = ChatPromptTemplate.from_template("List {n} {subject}.\n{format_instructions}").partial(
        format_instructions=parser.get_format_instructions()
    )
    return (prompt | llm | parser).invoke({"n": n, "subject": subject})
