"""Keyword retrieval using the BM25 ranking function."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from advanced_rag.storage.vector_store import SearchResult

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


class BM25Retriever:
    """Load processed chunks and rank them by query-term relevance."""

    def __init__(
        self,
        documents_file: str | Path,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero.")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one.")

        self._documents = self._load_documents(Path(documents_file))
        self._token_counts = [
            Counter(_TOKEN_PATTERN.findall(document.text.casefold()))
            for document in self._documents
        ]
        self._document_lengths = [sum(counts.values()) for counts in self._token_counts]
        self._document_frequencies: Counter[str] = Counter()
        for token_counts in self._token_counts:
            self._document_frequencies.update(token_counts.keys())

        self._average_document_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths
            else 0.0
        )
        self._k1 = k1
        self._b = b

    def retrieve(self, question: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return the top lexical matches for a non-empty question."""
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_terms = Counter(_TOKEN_PATTERN.findall(normalized_question.casefold()))
        if not query_terms or not self._documents or not self._average_document_length:
            return []

        document_count = len(self._documents)
        scored_documents: list[tuple[float, int]] = []
        for index, token_counts in enumerate(self._token_counts):
            document_length = self._document_lengths[index]
            score = 0.0
            for term, query_frequency in query_terms.items():
                term_frequency = token_counts.get(term, 0)
                if not term_frequency:
                    continue

                document_frequency = self._document_frequencies[term]
                inverse_document_frequency = math.log1p(
                    (document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_normalization = self._k1 * (
                    1
                    - self._b
                    + self._b * document_length / self._average_document_length
                )
                score += (
                    query_frequency
                    * inverse_document_frequency
                    * term_frequency
                    * (self._k1 + 1)
                    / (term_frequency + length_normalization)
                )

            if score > 0:
                scored_documents.append((score, index))

        scored_documents.sort(key=lambda item: (-item[0], item[1]))
        return [
            replace(self._documents[index], bm25_score=score)
            for score, index in scored_documents[:top_k]
        ]

    @staticmethod
    def _load_documents(documents_file: Path) -> list[SearchResult]:
        if not documents_file.is_file():
            raise FileNotFoundError(
                f"Processed chunk file not found: {documents_file}. "
                "Run the ingestion command first."
            )

        documents: list[SearchResult] = []
        with documents_file.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON in processed chunk file at line {line_number}."
                    ) from error

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Processed chunk at line {line_number} must be a JSON object."
                    )
                text = record.get("text")
                source = record.get("source")
                metadata = record.get("metadata")
                if not isinstance(text, str) or not isinstance(source, str):
                    raise ValueError(
                        f"Processed chunk at line {line_number} must include text and source."
                    )
                if not isinstance(metadata, dict) or not all(
                    isinstance(key, str)
                    and isinstance(value, (str, int))
                    and not isinstance(value, bool)
                    for key, value in metadata.items()
                ):
                    raise ValueError(
                        f"Processed chunk at line {line_number} has invalid metadata."
                    )

                documents.append(
                    SearchResult(
                        text=text,
                        source=source,
                        metadata=metadata,
                        distance=None,
                    )
                )
        return documents
