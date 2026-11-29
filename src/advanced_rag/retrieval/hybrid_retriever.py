"""Hybrid vector and BM25 retrieval with reciprocal rank fusion."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from advanced_rag.retrieval.bm25 import BM25Retriever
from advanced_rag.retrieval.vector_retriever import VectorRetriever
from advanced_rag.storage.vector_store import SearchResult

_RRF_OFFSET = 60


@dataclass(frozen=True)
class HybridSearchResults:
    """Ranked result lists from each retriever and their fused selection."""

    vector_results: tuple[SearchResult, ...]
    bm25_results: tuple[SearchResult, ...]
    hybrid_results: tuple[SearchResult, ...]


@dataclass
class _FusionCandidate:
    result: SearchResult
    score: float = 0.0
    vector_distance: float | None = None
    bm25_score: float | None = None


class HybridRetriever:
    """Retrieve vector and keyword candidates, then fuse their rankings."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
    ) -> None:
        self._vector_retriever = vector_retriever
        self._bm25_retriever = bm25_retriever

    def retrieve(self, question: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return the fused top-k results."""
        return list(self.retrieve_with_scores(question, top_k=top_k).hybrid_results)

    def retrieve_with_scores(
        self,
        question: str,
        *,
        top_k: int = 5,
    ) -> HybridSearchResults:
        """Return each top-k candidate list and the final RRF-ranked top-k."""
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        vector_results = self._vector_retriever.retrieve(
            normalized_question,
            top_k=top_k,
        )
        bm25_results = self._bm25_retriever.retrieve(
            normalized_question,
            top_k=top_k,
        )

        candidates: dict[tuple[object, ...], _FusionCandidate] = {}
        self._add_ranked_results(candidates, vector_results, "vector")
        self._add_ranked_results(candidates, bm25_results, "bm25")

        ranked_candidates = sorted(
            candidates.values(),
            key=lambda candidate: candidate.score,
            reverse=True,
        )
        hybrid_results = tuple(
            replace(
                candidate.result,
                distance=candidate.vector_distance,
                bm25_score=candidate.bm25_score,
                rrf_score=candidate.score,
            )
            for candidate in ranked_candidates[:top_k]
        )
        return HybridSearchResults(
            vector_results=tuple(vector_results),
            bm25_results=tuple(bm25_results),
            hybrid_results=hybrid_results,
        )

    @staticmethod
    def _add_ranked_results(
        candidates: dict[tuple[object, ...], _FusionCandidate],
        results: list[SearchResult],
        search_type: Literal["vector", "bm25"],
    ) -> None:
        for rank, result in enumerate(results, start=1):
            key = (
                result.source,
                result.text,
                tuple(sorted(result.metadata.items())),
            )
            candidate = candidates.get(key)
            if candidate is None:
                candidate = _FusionCandidate(result=result)
                candidates[key] = candidate

            candidate.score += 1 / (_RRF_OFFSET + rank)
            if search_type == "vector":
                candidate.vector_distance = result.distance
            else:
                candidate.bm25_score = result.bm25_score
