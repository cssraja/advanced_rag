from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from advanced_rag.ingestion import cli
from advanced_rag.ingestion.chunking import chunk_documents
from advanced_rag.ingestion.loaders import Document
from advanced_rag.ingestion.service import IngestionSummary


def test_chunk_documents_adds_overlap_and_preserves_metadata() -> None:
    document = Document(
        text=f"{'A' * 40} {'B' * 40}",
        source="book.pdf",
        metadata={"page": 3},
    )

    chunks = list(chunk_documents([document], chunk_size=50, overlap=5))

    assert len(chunks) == 2
    assert all(len(chunk.text) <= 50 for chunk in chunks)
    assert chunks[0].text.endswith("A" * 5)
    assert chunks[1].text.startswith("A" * 4)
    assert [chunk.metadata for chunk in chunks] == [
        {"page": 3, "chunk_index": 0},
        {"page": 3, "chunk_index": 1},
    ]
    assert all(chunk.source == "book.pdf" for chunk in chunks)


def test_chunk_documents_does_not_mix_sources() -> None:
    documents = [
        Document(text="First source.", source="first.pdf", metadata={"page": 1}),
        Document(
            text="Second source.", source="second.html", metadata={"title": "Second"}
        ),
    ]

    chunks = list(chunk_documents(documents))

    assert [chunk.source for chunk in chunks] == ["first.pdf", "second.html"]
    assert [chunk.text for chunk in chunks] == ["First source.", "Second source."]


def test_chunk_documents_skips_empty_text() -> None:
    document = Document(text=" \n ", source="empty.pdf", metadata={})

    assert list(chunk_documents([document])) == []


def test_cli_delegates_ingestion_to_shared_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = Document(text="abcdefghij", source="book.pdf", metadata={"page": 1})
    output_path = tmp_path / "processed" / "chunks.jsonl"
    index_directory = tmp_path / "index"
    ingest_documents = Mock(
        return_value=IngestionSummary(
            chunk_count=3,
            indexed_count=3,
            output_path=output_path,
            index_directory=index_directory,
        )
    )
    monkeypatch.setattr(cli, "ingest_documents", ingest_documents)
    monkeypatch.setattr(
        cli,
        "_load_configured_documents",
        lambda *_args, **_kwargs: [document],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "advanced-rag-ingest",
            "--config",
            str(tmp_path / "sources.yaml"),
            "--pdf-directory",
            str(tmp_path),
            "--output",
            str(output_path),
            "--index-directory",
            str(index_directory),
            "--chunk-size",
            "5",
            "--chunk-overlap",
            "1",
        ],
    )

    cli.main()

    documents = list(ingest_documents.call_args.args[0])
    assert documents == [document]
    assert ingest_documents.call_args.kwargs == {
        "output_path": output_path,
        "index_directory": index_directory,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "chunk_size": 5,
        "chunk_overlap": 1,
    }


def test_configured_documents_load_files_without_fetching_websites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "sources.yaml"
    config_path.write_text(
        "websites:\n  - https://example.com/guide\n",
        encoding="utf-8",
    )
    input_directory = tmp_path / "raw"
    input_directory.mkdir()

    document = Document(text="Markdown content", source="source.md", metadata={})
    document_loader = Mock(return_value=iter([document]))
    website_loader = Mock()
    monkeypatch.setattr(cli, "load_document_directory", document_loader)
    monkeypatch.setattr(cli, "load_website", website_loader, raising=False)

    documents = list(
        cli._load_configured_documents(config_path, input_directory, ocr=False)
    )

    assert documents == [document]
    document_loader.assert_called_once_with(input_directory, ocr=False)
    website_loader.assert_not_called()


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_chunk_documents_rejects_invalid_sizes(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        list(chunk_documents([], chunk_size=chunk_size, overlap=overlap))
