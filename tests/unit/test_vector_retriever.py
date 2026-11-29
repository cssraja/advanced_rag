from __future__ import annotations

from typing import cast
from unittest.mock import Mock

import pytest

from advanced_rag.retrieval.vector_retriever import VectorRetriever
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore, SearchResult


def test_retriever_embeds_question_and_returns_search_results() -> None:
    embedder = Mock(spec=LocalEmbeddings)
    embedder.embed_query.return_value = [0.1, 0.2]
    vector_store = Mock(spec=ChromaVectorStore)
    expected_results = [
        SearchResult(
            text="Relevant chunk",
            source="book.pdf",
            metadata={"citation": "book.pdf, p. 1"},
            distance=0.1,
        )
    ]
    vector_store.search.return_value = expected_results
    retriever = VectorRetriever(
        cast(LocalEmbeddings, embedder),
        cast(ChromaVectorStore, vector_store),
    )

    results = retriever.retrieve("  Where is the answer?  ", top_k=3)

    embedder.embed_query.assert_called_once_with("Where is the answer?")
    vector_store.search.assert_called_once_with([0.1, 0.2], top_k=3)
    assert results == expected_results


@pytest.mark.parametrize(
    ("question", "top_k", "message"),
    [
        ("  ", 5, "question cannot be empty"),
        ("A valid question", 0, "top_k must be greater than zero"),
    ],
)
def test_retriever_rejects_invalid_input(
    question: str,
    top_k: int,
    message: str,
) -> None:
    embedder = Mock(spec=LocalEmbeddings)
    vector_store = Mock(spec=ChromaVectorStore)
    retriever = VectorRetriever(
        cast(LocalEmbeddings, embedder),
        cast(ChromaVectorStore, vector_store),
    )

    with pytest.raises(ValueError, match=message):
        retriever.retrieve(question, top_k=top_k)

    embedder.embed_query.assert_not_called()
    vector_store.search.assert_not_called()
