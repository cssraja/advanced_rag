"""Command-line entry point for retrieving relevant indexed chunks."""

from __future__ import annotations

import argparse
from pathlib import Path

from advanced_rag.generation import OllamaChatModel, build_rag_prompt
from advanced_rag.retrieval import (
    BM25Retriever,
    HybridRetriever,
    HybridSearchResults,
    VectorRetriever,
)
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Answer a question using hybrid vector and BM25 search with a local "
            "Ollama model."
        )
    )
    parser.add_argument("--question", required=True, help="Question to search for.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Candidates from each search and final fused results (default: 5).",
    )
    parser.add_argument(
        "--index-directory",
        type=Path,
        default=project_root / "data" / "index",
    )
    parser.add_argument(
        "--documents-file",
        type=Path,
        default=project_root / "data" / "processed" / "documents.jsonl",
        help="Processed chunks used by BM25 keyword search.",
    )
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-small-en-v1.5",
        help="The same FastEmbed model used to build the index.",
    )
    parser.add_argument(
        "--chat-model",
        default="llama3.2:3b",
        help="Ollama chat model to use for answer generation.",
    )
    parser.add_argument(
        "--ollama-base-url",
        default="http://localhost:11434",
        help="Base URL of the Ollama server.",
    )
    args = parser.parse_args()

    embedder = LocalEmbeddings(model_name=args.embedding_model)
    vector_store = ChromaVectorStore(args.index_directory)
    vector_retriever = VectorRetriever(embedder, vector_store)
    bm25_retriever = BM25Retriever(args.documents_file)
    retriever = HybridRetriever(vector_retriever, bm25_retriever)
    search_results = retriever.retrieve_with_scores(args.question, top_k=args.top_k)
    _print_retrieval_scores(search_results)

    results = list(search_results.hybrid_results)
    if not results:
        print("No matching chunks found. Build the index before searching.")
        return

    messages = build_rag_prompt(args.question, results)
    answer = OllamaChatModel(
        model_name=args.chat_model,
        base_url=args.ollama_base_url,
    ).generate(messages)

    print("\nAnswer:")
    print(answer)
    print("\nSources:")
    for source_number, result in enumerate(results, start=1):
        citation = result.metadata.get("citation")
        if not isinstance(citation, str):
            citation = result.source
        print(f"[S{source_number}] {citation}")


def _print_retrieval_scores(search_results: HybridSearchResults) -> None:
    bm25_results = search_results.bm25_results
    print("=== BM25 Retriever Results ===")
    if not bm25_results:
        print("[BM25 Retriever] no matches")
    for rank, result in enumerate(bm25_results, start=1):
        if result.bm25_score is None:
            raise RuntimeError("BM25 result is missing its score.")
        print(f"[BM25 Retriever] rank={rank} score={result.bm25_score:.6f}")

    vector_results = search_results.vector_results
    print("\n=== Vector Retriever Results ===")
    if not vector_results:
        print("[Vector Retriever] no matches")
    for rank, result in enumerate(vector_results, start=1):
        if result.distance is None:
            raise RuntimeError("Vector result is missing its distance.")
        print(f"[Vector Retriever] rank={rank} distance={result.distance:.6f}")

    hybrid_results = search_results.hybrid_results
    print("\n=== Hybrid Retriever Results ===")
    if not hybrid_results:
        print("[Hybrid Retriever] no matches")
    for rank, result in enumerate(hybrid_results, start=1):
        if result.rrf_score is None:
            raise RuntimeError("Hybrid result is missing its RRF score.")
        selected_by: list[str] = []
        if result.distance is not None:
            selected_by.append("Vector Retriever")
        if result.bm25_score is not None:
            selected_by.append("BM25 Retriever")
        if not selected_by:
            raise RuntimeError("Hybrid result has no contributing retriever.")
        print(
            f"[Hybrid Retriever] rank={rank} RRF score={result.rrf_score:.6f} "
            f"selected by={'+'.join(selected_by)}"
        )


if __name__ == "__main__":
    main()
