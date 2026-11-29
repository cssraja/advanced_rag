from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from advanced_rag.ingestion import cli
from advanced_rag.ingestion.chunking import chunk_documents
from advanced_rag.ingestion.loaders import Document
from advanced_rag.ingestion.pii import mask_pii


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


def test_cli_writes_chunk_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = Document(text="abcdefghij", source="book.pdf", metadata={"page": 1})
    output_path = tmp_path / "processed" / "chunks.jsonl"
    embedder = Mock()
    embedder.embed_documents.return_value = [[0.1], [0.2], [0.3]]
    store = Mock()
    monkeypatch.setattr(cli, "LocalEmbeddings", lambda **_kwargs: embedder)
    monkeypatch.setattr(cli, "ChromaVectorStore", lambda *_args, **_kwargs: store)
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
            "--chunk-size",
            "5",
            "--chunk-overlap",
            "1",
        ],
    )

    cli.main()

    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert [record["text"] for record in records] == ["abcde", "efghi", "ij"]
    assert [record["metadata"]["chunk_index"] for record in records] == [0, 1, 2]
    store.replace_documents.assert_called_once()


def test_cli_masks_pii_before_writing_and_embedding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = Document(
        text="Email a@example.com or call 1234567890.",
        source="book.pdf",
        metadata={"page": 1},
    )
    expected_text = mask_pii(document.text)
    output_path = tmp_path / "processed" / "chunks.jsonl"
    embedder = Mock()
    embedder.embed_documents.return_value = [[0.1]]
    store = Mock()
    monkeypatch.setattr(cli, "LocalEmbeddings", lambda **_kwargs: embedder)
    monkeypatch.setattr(cli, "ChromaVectorStore", lambda *_args, **_kwargs: store)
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
            str(tmp_path / "index"),
        ],
    )

    cli.main()

    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert records[0]["text"] == expected_text
    assert "a@example.com" not in records[0]["text"]
    assert "1234567890" not in records[0]["text"]
    embedder.embed_documents.assert_called_once_with([expected_text])
    indexed_documents = store.replace_documents.call_args.args[0]
    assert indexed_documents[0].text == expected_text


def test_configured_documents_load_pdfs_without_fetching_websites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "sources.yaml"
    config_path.write_text(
        "websites:\n  - https://example.com/guide\n",
        encoding="utf-8",
    )
    pdf_directory = tmp_path / "raw"
    pdf_directory.mkdir()
    pdf_path = pdf_directory / "source.pdf"
    pdf_path.touch()

    pdf_document = Document(text="PDF content", source="source.pdf", metadata={})
    pdf_loader = Mock(return_value=[pdf_document])
    website_loader = Mock()
    monkeypatch.setattr(cli, "load_pdf", pdf_loader)
    monkeypatch.setattr(cli, "load_website", website_loader, raising=False)

    documents = list(
        cli._load_configured_documents(config_path, pdf_directory, ocr=False)
    )

    assert documents == [pdf_document]
    pdf_loader.assert_called_once_with(pdf_path, ocr=False)
    website_loader.assert_not_called()


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_chunk_documents_rejects_invalid_sizes(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        list(chunk_documents([], chunk_size=chunk_size, overlap=overlap))
