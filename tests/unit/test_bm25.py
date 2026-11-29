from __future__ import annotations

import json
from pathlib import Path

import pytest

from advanced_rag.retrieval.bm25 import BM25Retriever


def _write_chunks(path: Path, chunks: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(chunk) + "\n" for chunk in chunks),
        encoding="utf-8",
    )


def test_bm25_returns_top_keyword_matches(tmp_path: Path) -> None:
    documents_file = tmp_path / "documents.jsonl"
    _write_chunks(
        documents_file,
        [
            {
                "text": "Kestrel kestrel astronomy",
                "source": "first.pdf",
                "metadata": {"page": 1},
            },
            {
                "text": "Kestrel astronomy",
                "source": "second.pdf",
                "metadata": {"page": 2},
            },
            {
                "text": "Ocean currents",
                "source": "third.pdf",
                "metadata": {"page": 3},
            },
        ],
    )

    results = BM25Retriever(documents_file).retrieve("KESTREL", top_k=5)

    assert [result.source for result in results] == ["first.pdf", "second.pdf"]
    assert results[0].bm25_score is not None
    assert results[1].bm25_score is not None
    assert results[0].bm25_score > results[1].bm25_score
    assert all(result.distance is None for result in results)


def test_bm25_returns_no_results_for_nonmatching_terms(tmp_path: Path) -> None:
    documents_file = tmp_path / "documents.jsonl"
    _write_chunks(
        documents_file,
        [{"text": "Only solar content", "source": "solar.pdf", "metadata": {}}],
    )

    assert BM25Retriever(documents_file).retrieve("volcano") == []


def test_bm25_requires_processed_chunks_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Run the ingestion command first"):
        BM25Retriever(tmp_path / "missing.jsonl")


@pytest.mark.parametrize(
    ("question", "top_k", "message"),
    [
        ("  ", 5, "question cannot be empty"),
        ("valid", 0, "top_k must be greater than zero"),
    ],
)
def test_bm25_rejects_invalid_search_input(
    tmp_path: Path,
    question: str,
    top_k: int,
    message: str,
) -> None:
    documents_file = tmp_path / "documents.jsonl"
    _write_chunks(
        documents_file,
        [{"text": "Any content", "source": "file.pdf", "metadata": {}}],
    )
    retriever = BM25Retriever(documents_file)

    with pytest.raises(ValueError, match=message):
        retriever.retrieve(question, top_k=top_k)
