"""Local embedding generation for document and query text."""

from __future__ import annotations

from collections.abc import Sequence

from fastembed import TextEmbedding


class LocalEmbeddings:
    """Create embeddings locally with a FastEmbed-supported model."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        embedder: TextEmbedding | None = None,
    ) -> None:
        self.model_name = model_name
        self._embedder = (
            embedder if embedder is not None else TextEmbedding(model_name=model_name)
        )

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
    ) -> list[list[float]]:
        """Embed texts in batches and preserve their input order."""
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")
        if any(not text.strip() for text in texts):
            raise ValueError("Embedding inputs cannot be empty.")

        return [
            vector.tolist()
            for vector in self._embedder.embed(texts, batch_size=batch_size)
        ]

    def embed_query(self, text: str) -> list[float]:
        """Embed one query using the same model as the indexed documents."""
        return self.embed_documents([text])[0]
