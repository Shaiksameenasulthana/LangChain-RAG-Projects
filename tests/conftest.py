"""Shared fakes so the whole suite runs offline, with no API key and no network."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

ROOT = Path(__file__).resolve().parents[1]


class FakeChat(GenericFakeChatModel):
    """Chat model returning canned text; `structured` maps a Pydantic schema -> instance."""

    structured: dict = {}

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _prompt: self.structured[schema])


@pytest.fixture
def fake_llm():
    def make(text: str = "fake answer", structured: dict | None = None) -> FakeChat:
        return FakeChat(messages=itertools.cycle([AIMessage(content=text)]), structured=structured or {})

    return make


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=64)


@pytest.fixture
def root() -> Path:
    return ROOT
