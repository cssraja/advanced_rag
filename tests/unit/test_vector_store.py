from __future__ import annotations

from pathlib import Path

import pytest

from advanced_rag.ingestion.loaders import Document
from advanced_rag.storage.vector_store import ChromaVectorStore


def test_vector_store_replaces_documents_and_searches_with_metadata(
    tmp_path: Path,
) -> None:
    store = ChromaVectorStore(tmp_path, collection_name="test_chunks")
    first_document = Document(
        text="The maple is a tree.",
        source="book.pdf",
        metadata={"page": 4, "chunk_index": 0, "citation": "book.pdf, p. 4"},
    )
    second_document = Document(
        text="The river flows west.",
        source="book.pdf",
        metadata={"page": 5, "chunk_index": 0},
    )

    store.replace_documents(
        [first_document, second_document],
        [[1.0, 0.0], [0.0, 1.0]],
    )

    results = store.search([1.0, 0.0], top_k=1)
    assert store.count == 2
    assert len(results) == 1
    assert results[0].text == first_document.text
    assert results[0].source == first_document.source
    assert results[0].metadata == first_document.metadata
    assert results[0].metadata["citation"] == "book.pdf, p. 4"
    assert results[0].distance == pytest.approx(0.0)

    store.replace_documents([second_document], [[0.0, 1.0]])
    assert store.count == 1
    assert store.search([0.0, 1.0])[0].text == second_document.text


def test_vector_store_rejects_mismatched_documents_and_embeddings(
    tmp_path: Path,
) -> None:
    store = ChromaVectorStore(tmp_path, collection_name="validation_chunks")
    document = Document(text="One chunk", source="book.pdf", metadata={})

    with pytest.raises(ValueError, match="exactly one embedding"):
        store.replace_documents([document], [])
