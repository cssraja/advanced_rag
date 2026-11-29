from __future__ import annotations

from unittest.mock import Mock

import pytest

from advanced_rag.retrieval.bm25 import BM25Retriever
from advanced_rag.retrieval.hybrid_retriever import HybridRetriever
from advanced_rag.retrieval.vector_retriever import VectorRetriever
from advanced_rag.storage.vector_store import SearchResult


def _result(
    label: str,
    *,
    distance: float | None = None,
    bm25_score: float | None = None,
) -> SearchResult:
    return SearchResult(
        text=label,
        source="book.pdf",
        metadata={"citation": label},
        distance=distance,
        bm25_score=bm25_score,
    )


def test_hybrid_retriever_fuses_vector_and_bm25_rankings() -> None:
    vector_retriever = Mock(spec=VectorRetriever)
    vector_retriever.retrieve.return_value = [
        _result(label, distance=rank / 100)
        for rank, label in enumerate(["A", "B", "C", "D", "E"], start=1)
    ]
    bm25_retriever = Mock(spec=BM25Retriever)
    bm25_retriever.retrieve.return_value = [
        _result(label, bm25_score=10 - rank)
        for rank, label in enumerate(["F", "G", "H", "A", "B"], start=1)
    ]
    hybrid_retriever = HybridRetriever(vector_retriever, bm25_retriever)

    results = hybrid_retriever.retrieve("  a query  ", top_k=5)

    vector_retriever.retrieve.assert_called_once_with("a query", top_k=5)
    bm25_retriever.retrieve.assert_called_once_with("a query", top_k=5)
    assert [result.text for result in results] == ["A", "B", "F", "G", "C"]
    assert results[0].distance == pytest.approx(0.01)
    assert results[0].bm25_score == 6
    assert results[2].distance is None
    assert results[2].bm25_score == 9
    assert all(result.rrf_score is not None for result in results)


@pytest.mark.parametrize(
    ("question", "top_k", "message"),
    [
        ("  ", 5, "question cannot be empty"),
        ("valid", 0, "top_k must be greater than zero"),
    ],
)
def test_hybrid_retriever_rejects_invalid_search_input(
    question: str,
    top_k: int,
    message: str,
) -> None:
    vector_retriever = Mock(spec=VectorRetriever)
    bm25_retriever = Mock(spec=BM25Retriever)
    hybrid_retriever = HybridRetriever(vector_retriever, bm25_retriever)

    with pytest.raises(ValueError, match=message):
        hybrid_retriever.retrieve(question, top_k=top_k)

    vector_retriever.retrieve.assert_not_called()
    bm25_retriever.retrieve.assert_not_called()
