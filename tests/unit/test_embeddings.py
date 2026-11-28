from __future__ import annotations

from typing import cast
from unittest.mock import Mock

from fastembed import TextEmbedding
import pytest

from advanced_rag.storage.embeddings import LocalEmbeddings


class _FakeVector:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return self._values


def test_embed_documents_batches_inputs_and_preserves_order() -> None:
    backend = Mock(spec=TextEmbedding)
    backend.embed.return_value = [
        _FakeVector([1.0, 0.0]),
        _FakeVector([0.0, 1.0]),
        _FakeVector([0.5, 0.5]),
    ]
    embedder = LocalEmbeddings(embedder=cast(TextEmbedding, backend))

    vectors = embedder.embed_documents(["first", "second", "third"], batch_size=2)

    assert vectors == [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
    backend.embed.assert_called_once_with(
        ["first", "second", "third"],
        batch_size=2,
    )


def test_embed_query_uses_same_embedding_model() -> None:
    backend = Mock(spec=TextEmbedding)
    backend.embed.return_value = [_FakeVector([0.2, 0.8])]
    embedder = LocalEmbeddings(embedder=cast(TextEmbedding, backend))

    assert embedder.embed_query("a question") == [0.2, 0.8]
    backend.embed.assert_called_once_with(["a question"], batch_size=64)


def test_embed_documents_rejects_empty_text() -> None:
    embedder = LocalEmbeddings(embedder=cast(TextEmbedding, Mock(spec=TextEmbedding)))
    with pytest.raises(ValueError, match="cannot be empty"):
        embedder.embed_documents(["valid", "  "])
