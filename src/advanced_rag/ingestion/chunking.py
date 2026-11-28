"""Split source documents into overlapping, metadata-preserving chunks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from advanced_rag.ingestion.loaders import Document

_BOUNDARIES = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ")


def chunk_documents(
    documents: Iterable[Document],
    *,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> Iterator[Document]:
    """Yield character-sized chunks without mixing documents or losing metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    for document in documents:
        text = document.text.strip()
        if not text:
            continue

        start = 0
        chunk_index = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                minimum_boundary = start + max(overlap + 1, chunk_size // 2)
                for boundary in _BOUNDARIES:
                    boundary_index = text.rfind(boundary, minimum_boundary, end)
                    if boundary_index >= minimum_boundary:
                        end = boundary_index + len(boundary)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                metadata = dict(document.metadata)
                metadata["chunk_index"] = chunk_index
                yield Document(
                    text=chunk_text,
                    source=document.source,
                    metadata=metadata,
                )
                chunk_index += 1

            if end >= len(text):
                break

            next_start = max(start + 1, end - overlap)
            while next_start < len(text) and text[next_start].isspace():
                next_start += 1
            start = next_start
