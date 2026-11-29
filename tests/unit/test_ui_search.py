from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from advanced_rag.retrieval import BM25Retriever, HybridRetriever, VectorRetriever
from advanced_rag.retrieval.hybrid_retriever import HybridSearchResults
from advanced_rag.storage.vector_store import SearchResult
from advanced_rag.ui import app


def _result(
    text: str,
    *,
    distance: float | None = None,
    bm25_score: float | None = None,
) -> SearchResult:
    return SearchResult(
        text=text,
        source="source.txt",
        metadata={"citation": "source.txt"},
        distance=distance,
        bm25_score=bm25_score,
    )


def test_vector_only_search_does_not_initialize_bm25(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector_retriever = Mock(spec=VectorRetriever)
    expected_results = [_result("vector", distance=0.2)]
    vector_retriever.retrieve.return_value = expected_results
    vector_factory = Mock(return_value=vector_retriever)
    bm25_factory = Mock(spec=BM25Retriever)
    monkeypatch.setattr(app, "_create_vector_retriever", vector_factory)
    monkeypatch.setattr(app, "BM25Retriever", bm25_factory)

    results, hybrid_results = app._retrieve_selected(
        "question",
        5,
        use_vector_search=True,
        use_bm25_search=False,
        index_directory=tmp_path / "index",
        documents_path=tmp_path / "documents.jsonl",
    )

    assert results == expected_results
    assert hybrid_results is None
    vector_retriever.retrieve.assert_called_once_with("question", top_k=5)
    bm25_factory.assert_not_called()


def test_bm25_only_search_does_not_initialize_vector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bm25_retriever = Mock(spec=BM25Retriever)
    expected_results = [_result("keyword", bm25_score=1.2)]
    bm25_retriever.retrieve.return_value = expected_results
    bm25_factory = Mock(return_value=bm25_retriever)
    vector_factory = Mock()
    monkeypatch.setattr(app, "BM25Retriever", bm25_factory)
    monkeypatch.setattr(app, "_create_vector_retriever", vector_factory)

    results, hybrid_results = app._retrieve_selected(
        "question",
        3,
        use_vector_search=False,
        use_bm25_search=True,
        index_directory=tmp_path / "index",
        documents_path=tmp_path / "documents.jsonl",
    )

    assert results == expected_results
    assert hybrid_results is None
    bm25_factory.assert_called_once_with(tmp_path / "documents.jsonl")
    bm25_retriever.retrieve.assert_called_once_with("question", top_k=3)
    vector_factory.assert_not_called()


def test_both_searches_use_hybrid_retrieval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector_retriever = Mock(spec=VectorRetriever)
    bm25_retriever = Mock(spec=BM25Retriever)
    fused_result = _result("fused", distance=0.2, bm25_score=1.2)
    hybrid_results = HybridSearchResults(
        vector_results=(_result("vector", distance=0.2),),
        bm25_results=(_result("keyword", bm25_score=1.2),),
        hybrid_results=(fused_result,),
    )
    hybrid_retriever = Mock(spec=HybridRetriever)
    hybrid_retriever.retrieve_with_scores.return_value = hybrid_results
    monkeypatch.setattr(
        app,
        "_create_vector_retriever",
        Mock(return_value=vector_retriever),
    )
    monkeypatch.setattr(app, "BM25Retriever", Mock(return_value=bm25_retriever))
    monkeypatch.setattr(
        app,
        "HybridRetriever",
        Mock(return_value=hybrid_retriever),
    )

    results, actual_hybrid_results = app._retrieve_selected(
        "question",
        4,
        use_vector_search=True,
        use_bm25_search=True,
        index_directory=tmp_path / "index",
        documents_path=tmp_path / "documents.jsonl",
    )

    assert results == [fused_result]
    assert actual_hybrid_results == hybrid_results
    hybrid_retriever.retrieve_with_scores.assert_called_once_with(
        "question",
        top_k=4,
    )
    vector_retriever.retrieve.assert_not_called()
    bm25_retriever.retrieve.assert_not_called()


def test_search_requires_at_least_one_retriever(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector_factory = Mock()
    bm25_factory = Mock()
    monkeypatch.setattr(app, "_create_vector_retriever", vector_factory)
    monkeypatch.setattr(app, "BM25Retriever", bm25_factory)

    with pytest.raises(ValueError, match="Select Vector search, BM25 search, or both"):
        app._retrieve_selected(
            "question",
            5,
            use_vector_search=False,
            use_bm25_search=False,
            index_directory=tmp_path / "index",
            documents_path=tmp_path / "documents.jsonl",
        )

    vector_factory.assert_not_called()
    bm25_factory.assert_not_called()


def test_result_row_places_text_left_and_score_right(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    columns_calls: list[tuple[list[int], str]] = []
    left_text: list[str] = []
    right_text: list[str] = []
    captions: list[str] = []

    def columns(
        widths: list[int],
        *,
        vertical_alignment: str,
    ) -> tuple[object, object]:
        columns_calls.append((widths, vertical_alignment))
        return nullcontext(), nullcontext()

    monkeypatch.setattr(app.st, "columns", columns)
    monkeypatch.setattr(app.st, "text", left_text.append)
    monkeypatch.setattr(app.st, "write", right_text.append)
    monkeypatch.setattr(app.st, "caption", captions.append)

    app._show_result_row(
        _result("Retrieved passage"),
        rank=1,
        score_label="Score",
        score=0.75,
        selected_by=["Vector", "BM25"],
    )

    assert columns_calls == [([4, 1], "top")]
    assert left_text == ["Retrieved passage"]
    assert right_text == ["Score: 0.750000"]
    assert captions == ["Rank 1", "Selected by Vector + BM25"]
