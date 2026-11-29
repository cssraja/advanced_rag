"""Question-to-chunk retrieval using local embeddings and Chroma."""

from __future__ import annotations

from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore, SearchResult


class VectorRetriever:
    """Embed questions and return their nearest indexed chunks."""

    def __init__(
        self,
        embedder: LocalEmbeddings,
        vector_store: ChromaVectorStore,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store

    def retrieve(
        self,
        question: str,
        *,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Return the top matching chunks for a non-empty question."""
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self._embedder.embed_query(normalized_question)
        return self._vector_store.search(query_embedding, top_k=top_k)
