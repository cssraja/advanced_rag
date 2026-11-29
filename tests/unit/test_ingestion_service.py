from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from advanced_rag.ingestion.loaders import Document
from advanced_rag.ingestion.pii import mask_pii
from advanced_rag.ingestion import service


def test_load_document_directory_reads_supported_files_and_ignores_others(
    tmp_path: Path,
) -> None:
    input_directory = tmp_path / "raw"
    input_directory.mkdir()
    (input_directory / "second.txt").write_text("Plain text", encoding="utf-8")
    (input_directory / "first.md").write_text("Markdown", encoding="utf-8")
    (input_directory / "ignore.bin").write_bytes(b"not a supported document")

    documents = list(service.load_document_directory(input_directory))

    assert [Path(document.source).name for document in documents] == [
        "first.md",
        "second.txt",
    ]
    assert [document.text for document in documents] == ["Markdown", "Plain text"]


def test_ingestion_masks_before_writing_and_embedding(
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
    index_directory = tmp_path / "index"
    embedder = Mock()
    embedder.embed_documents.return_value = [[0.1]]
    store = Mock()
    monkeypatch.setattr(service, "LocalEmbeddings", lambda **_kwargs: embedder)
    monkeypatch.setattr(
        service,
        "ChromaVectorStore",
        lambda *_args, **_kwargs: store,
    )

    summary = service.ingest_documents(
        [document],
        output_path=output_path,
        index_directory=index_directory,
    )

    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert records[0]["text"] == expected_text
    assert "a@example.com" not in records[0]["text"]
    assert "1234567890" not in records[0]["text"]
    embedder.embed_documents.assert_called_once_with([expected_text])
    indexed_documents = store.replace_documents.call_args.args[0]
    assert indexed_documents[0].text == expected_text
    assert summary.chunk_count == 1
    assert summary.indexed_count == store.count
    assert summary.output_path == output_path
    assert summary.index_directory == index_directory


def test_ingestion_fails_before_initializing_embedder_when_no_chunks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    embedder = Mock()
    monkeypatch.setattr(service, "LocalEmbeddings", lambda **_kwargs: embedder)

    with pytest.raises(ValueError, match="No text chunks were found"):
        service.ingest_documents(
            [Document(text="  ", source="empty.pdf", metadata={})],
            output_path=tmp_path / "documents.jsonl",
            index_directory=tmp_path / "index",
        )

    embedder.assert_not_called()
