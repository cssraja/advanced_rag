from __future__ import annotations

import json

import pytest

from advanced_rag.generation.prompts import build_rag_prompt
from advanced_rag.storage.vector_store import SearchResult


def test_build_rag_prompt_preserves_citations_and_source_metadata() -> None:
    chunk = SearchResult(
        text="The treaty was signed in 1840.",
        source="history.pdf",
        metadata={
            "page": 12,
            "chunk_index": 2,
            "citation": "history.pdf, p. 12",
        },
        distance=0.15,
    )

    messages = build_rag_prompt("When was the treaty signed?", [chunk])
    user_message = messages[1]["content"]
    source_json = user_message.split("Retrieved sources (JSON):\n", maxsplit=1)[1]
    sources = json.loads(source_json)

    assert messages[0]["role"] == "system"
    assert "When was the treaty signed?" in user_message
    assert sources == [
        {
            "citation_id": "S1",
            "citation": "history.pdf, p. 12",
            "source": "history.pdf",
            "metadata": {
                "page": 12,
                "chunk_index": 2,
                "citation": "history.pdf, p. 12",
            },
            "text": "The treaty was signed in 1840.",
        }
    ]


def test_build_rag_prompt_uses_source_if_citation_metadata_is_missing() -> None:
    chunk = SearchResult(
        text="Source text",
        source="https://example.com/article",
        metadata={"title": "Article"},
        distance=0.2,
    )

    messages = build_rag_prompt("Question?", [chunk])
    user_message = messages[1]["content"]
    sources = json.loads(
        user_message.split("Retrieved sources (JSON):\n", maxsplit=1)[1]
    )

    assert sources[0]["citation"] == "https://example.com/article"
    assert sources[0]["metadata"] == {"title": "Article"}


def test_build_rag_prompt_rejects_empty_question() -> None:
    with pytest.raises(ValueError, match="question cannot be empty"):
        build_rag_prompt("  ", [])
