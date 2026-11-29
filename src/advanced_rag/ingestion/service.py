"""Shared document chunking, PII masking, embedding, and indexing pipeline."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from advanced_rag.ingestion.chunking import chunk_documents
from advanced_rag.ingestion.loaders import (
    SUPPORTED_DOCUMENT_EXTENSIONS,
    Document,
    load_document,
)
from advanced_rag.ingestion.pii import mask_pii
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore


@dataclass(frozen=True)
class IngestionSummary:
    chunk_count: int
    indexed_count: int
    output_path: Path
    index_directory: Path


def load_document_directory(
    input_directory: str | Path,
    *,
    ocr: bool = False,
) -> Iterator[Document]:
    """Yield documents from every supported file in a directory."""
    directory = Path(input_directory)
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.casefold() in SUPPORTED_DOCUMENT_EXTENSIONS:
            yield from load_document(path, ocr=ocr)


def ingest_documents(
    documents: Iterable[Document],
    *,
    output_path: str | Path,
    index_directory: str | Path,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    chunk_size: int = 200,
    chunk_overlap: int = 30,
) -> IngestionSummary:
    """Mask, chunk, embed, persist, and index the supplied source documents."""
    processed_path = Path(output_path)
    persisted_index = Path(index_directory)
    chunks = list(
        chunk_documents(
            (replace(document, text=mask_pii(document.text)) for document in documents),
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )
    )
    if not chunks:
        raise ValueError(
            "No text chunks were found. Check the input directory and supported "
            "file formats. For PDFs without selectable text, install Tesseract "
            "and rerun with --ocr."
        )

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    with processed_path.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            output_file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    embedder = LocalEmbeddings(model_name=embedding_model)
    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
    vector_store = ChromaVectorStore(persisted_index)
    vector_store.replace_documents(chunks, embeddings)
    return IngestionSummary(
        chunk_count=len(chunks),
        indexed_count=vector_store.count,
        output_path=processed_path,
        index_directory=persisted_index,
    )
