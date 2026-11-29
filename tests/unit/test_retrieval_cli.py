from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from advanced_rag.retrieval import cli
from advanced_rag.generation import OllamaChatModel
from advanced_rag.retrieval.retriever import Retriever
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore, SearchResult


def test_cli_passes_retrieved_chunks_to_prompt_and_chat_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    embedder = Mock(spec=LocalEmbeddings)
    vector_store = Mock(spec=ChromaVectorStore)
    retriever = Mock(spec=Retriever)
    retriever.retrieve.return_value = [
        SearchResult(
            text="A retrieved passage.",
            source="book.pdf",
            metadata={"citation": "book.pdf, p. 7"},
            distance=0.12,
        )
    ]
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
    monkeypatch.setattr(cli, "Retriever", lambda *_args: retriever)
    monkeypatch.setattr(cli, "OllamaChatModel", lambda **_kwargs: chat_model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "advanced-rag-retrieve",
            "--question",
            "Where is the passage?",
            "--top-k",
            "3",
            "--index-directory",
            str(tmp_path),
        ],
    )

    cli.main()

    retriever.retrieve.assert_called_once_with("Where is the passage?", top_k=3)
    prompt_builder.assert_called_once_with(
        "Where is the passage?", retriever.retrieve.return_value
    )
    chat_model.generate.assert_called_once_with(messages)
    output = capsys.readouterr().out
    assert "The answer is supported. [S1]" in output
    assert "book.pdf, p. 7" in output


def test_cli_reports_when_index_has_no_matching_chunks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    retriever = Mock(spec=Retriever)
    retriever.retrieve.return_value = []
    monkeypatch.setattr(cli, "LocalEmbeddings", lambda **_kwargs: Mock())
    monkeypatch.setattr(cli, "ChromaVectorStore", lambda *_args: Mock())
    monkeypatch.setattr(cli, "Retriever", lambda *_args: retriever)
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
