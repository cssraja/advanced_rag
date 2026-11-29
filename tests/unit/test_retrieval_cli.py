from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from advanced_rag.generation import OllamaChatModel
from advanced_rag.retrieval import (
    BM25Retriever,
    HybridRetriever,
    HybridSearchResults,
    VectorRetriever,
)
from advanced_rag.retrieval import cli
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore, SearchResult


def test_cli_runs_both_searches_and_prints_fused_chunks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    embedder = Mock(spec=LocalEmbeddings)
    vector_store = Mock(spec=ChromaVectorStore)
    vector_retriever = Mock(spec=VectorRetriever)
    bm25_retriever = Mock(spec=BM25Retriever)
    hybrid_retriever = Mock(spec=HybridRetriever)
    fused_results = tuple(
        SearchResult(
            text=f"Private chunk text {number}.",
            source="book.pdf",
            metadata={"citation": f"book.pdf, p. {number}"},
            distance=number / 100 if number != 3 else None,
            bm25_score=float(number) if number != 2 else None,
            rrf_score=1 / (60 + number),
        )
        for number in range(1, 6)
    )
    search_results = HybridSearchResults(
        vector_results=tuple(
            SearchResult(
                text=f"Vector chunk {number}",
                source="book.pdf",
                metadata={"citation": f"book.pdf, p. {number}"},
                distance=number / 100,
            )
            for number in range(1, 6)
        ),
        bm25_results=tuple(
            SearchResult(
                text=f"BM25 chunk {number}",
                source="book.pdf",
                metadata={"citation": f"book.pdf, p. {number}"},
                distance=None,
                bm25_score=float(10 - number),
            )
            for number in range(1, 6)
        ),
        hybrid_results=fused_results,
    )
    hybrid_retriever.retrieve_with_scores.return_value = search_results
    messages = [
        {"role": "system", "content": "Use the sources."},
        {"role": "user", "content": "Question and sources."},
    ]
    chat_model = Mock(spec=OllamaChatModel)
    chat_model.generate.return_value = "The answer is supported. [S1]"
    prompt_builder = Mock(return_value=messages)
    monkeypatch.setattr(cli, "build_rag_prompt", prompt_builder)
    monkeypatch.setattr(cli, "LocalEmbeddings", lambda **_kwargs: embedder)
    monkeypatch.setattr(cli, "ChromaVectorStore", lambda *_args: vector_store)
    monkeypatch.setattr(cli, "VectorRetriever", lambda *_args: vector_retriever)
    monkeypatch.setattr(cli, "BM25Retriever", lambda *_args: bm25_retriever)
    hybrid_factory = Mock(return_value=hybrid_retriever)
    monkeypatch.setattr(cli, "HybridRetriever", hybrid_factory)
    monkeypatch.setattr(cli, "OllamaChatModel", lambda **_kwargs: chat_model)
    documents_file = tmp_path / "documents.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "advanced-rag-retrieve",
            "--question",
            "Where is the passage?",
            "--index-directory",
            str(tmp_path),
            "--documents-file",
            str(documents_file),
        ],
    )

    cli.main()

    hybrid_factory.assert_called_once_with(vector_retriever, bm25_retriever)
    hybrid_retriever.retrieve_with_scores.assert_called_once_with(
        "Where is the passage?", top_k=5
    )
    prompt_builder.assert_called_once_with("Where is the passage?", list(fused_results))
    chat_model.generate.assert_called_once_with(messages)
    output = capsys.readouterr().out
    assert "=== BM25 Retriever Results ===" in output
    assert "[BM25 Retriever] rank=1 score=" in output
    assert "=== Vector Retriever Results ===" in output
    assert "[Vector Retriever] rank=1 distance=" in output
    assert "=== Hybrid Retriever Results ===" in output
    assert "[Hybrid Retriever] rank=1 RRF score=" in output
    assert "selected by=Vector Retriever+BM25 Retriever" in output
    assert "selected by=Vector Retriever" in output
    assert "selected by=BM25 Retriever" in output
    assert "Private chunk text" not in output
    assert "The answer is supported. [S1]" in output


def test_cli_reports_when_index_has_no_matching_chunks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vector_retriever = Mock(spec=VectorRetriever)
    bm25_retriever = Mock(spec=BM25Retriever)
    retriever = Mock(spec=HybridRetriever)
    retriever.retrieve_with_scores.return_value = HybridSearchResults(
        vector_results=(),
        bm25_results=(),
        hybrid_results=(),
    )
    monkeypatch.setattr(cli, "LocalEmbeddings", lambda **_kwargs: Mock())
    monkeypatch.setattr(cli, "ChromaVectorStore", lambda *_args: Mock())
    monkeypatch.setattr(cli, "VectorRetriever", lambda *_args: vector_retriever)
    monkeypatch.setattr(cli, "BM25Retriever", lambda *_args: bm25_retriever)
    monkeypatch.setattr(cli, "HybridRetriever", lambda *_args: retriever)
    monkeypatch.setattr(
        cli,
        "build_rag_prompt",
        Mock(side_effect=AssertionError("Prompt should not be built without results.")),
    )
    monkeypatch.setattr(
        cli,
        "OllamaChatModel",
        Mock(side_effect=AssertionError("Chat model should not run without results.")),
    )
    monkeypatch.setattr(sys, "argv", ["advanced-rag-retrieve", "--question", "A query"])

    cli.main()

    assert "Build the index before searching." in capsys.readouterr().out
