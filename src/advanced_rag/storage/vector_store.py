"""Persistent Chroma storage for embedded RAG documents."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import chromadb
from chromadb.config import Settings

from advanced_rag.ingestion.loaders import Document

_STORE_BATCH_SIZE = 500


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with optional vector, BM25, and fusion scores."""

    text: str
    source: str
    metadata: dict[str, str | int]
    distance: float | None
    bm25_score: float | None = None
    rrf_score: float | None = None


class ChromaVectorStore:
    """Persist document embeddings locally and retrieve nearest chunks."""

    def __init__(
        self,
        persist_directory: str | Path,
        *,
        collection_name: str = "advanced_rag",
    ) -> None:
        directory = Path(persist_directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(directory),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        """Return the number of indexed chunks."""
        return self._collection.count()

    def replace_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]],
    ) -> None:
        """Replace the collection contents with the supplied documents."""
        if not documents:
            raise ValueError("Cannot build a vector index without documents.")
        if len(documents) != len(embeddings):
            raise ValueError("Each document must have exactly one embedding.")
        dimensions = {len(embedding) for embedding in embeddings}
        if 0 in dimensions or len(dimensions) != 1:
            raise ValueError("Embeddings must have one consistent, non-zero dimension.")

        ids = [self._document_id(document) for document in documents]
        if len(ids) != len(set(ids)):
            raise ValueError(
                "Document source and metadata must uniquely identify chunks."
            )

        existing_ids = self._collection.get(include=["metadatas"])["ids"]
        if existing_ids:
            self._collection.delete(ids=existing_ids)

        for start in range(0, len(documents), _STORE_BATCH_SIZE):
            end = start + _STORE_BATCH_SIZE
            batch_documents = documents[start:end]
            self._collection.add(
                ids=ids[start:end],
                documents=[document.text for document in batch_documents],
                embeddings=embeddings[start:end],
                metadatas=[
                    {**document.metadata, "source": document.source}
                    for document in batch_documents
                ],
            )

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Return the nearest chunks for a precomputed query embedding."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not query_embedding:
            raise ValueError("query_embedding cannot be empty.")

        count = self.count
        if count == 0:
            return []

        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"]
        metadatas = result["metadatas"]
        distances = result["distances"]
        if documents is None or metadatas is None or distances is None:
            raise RuntimeError("Vector store returned incomplete search results.")
        if not documents or not metadatas or not distances:
            return []

        search_results: list[SearchResult] = []
        for text, raw_metadata, distance in zip(
            documents[0],
            metadatas[0],
            distances[0],
            strict=True,
        ):
            if text is None or raw_metadata is None or distance is None:
                raise RuntimeError("Vector store returned an incomplete search result.")
            metadata = cast(dict[str, str | int], dict(raw_metadata))
            # Keep source separate from the remaining metadata in SearchResult.
            source = metadata.pop("source", None)
            if not isinstance(source, str):
                raise RuntimeError("Indexed chunk is missing its source metadata.")
            search_results.append(
                SearchResult(
                    text=text,
                    source=source,
                    metadata=metadata,
                    distance=float(distance),
                )
            )
        return search_results

    @staticmethod
    def _document_id(document: Document) -> str:
        identity = json.dumps(
            {"source": document.source, "metadata": document.metadata},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()
