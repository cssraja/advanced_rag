"""Command-line entry point for retrieving relevant indexed chunks."""

from __future__ import annotations

import argparse
from pathlib import Path

from advanced_rag.generation import OllamaChatModel, build_rag_prompt
from advanced_rag.retrieval.retriever import Retriever
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Answer a question using retrieved chunks and a local Ollama model."
    )
    parser.add_argument("--question", required=True, help="Question to search for.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of matching chunks to retrieve (default: 5).",
    )
    parser.add_argument(
        "--index-directory",
        type=Path,
        default=project_root / "data" / "index",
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
    retriever = Retriever(embedder, vector_store)
    results = retriever.retrieve(args.question, top_k=args.top_k)

    if not results:
        print("No matching chunks found. Build the index before searching.")
        return

    messages = build_rag_prompt(args.question, results)
    answer = OllamaChatModel(
        model_name=args.chat_model,
        base_url=args.ollama_base_url,
    ).generate(messages)

    print(answer)
    print("\nSources:")
    for source_number, result in enumerate(results, start=1):
        citation = result.metadata.get("citation")
        if not isinstance(citation, str):
            citation = result.source
        print(f"[S{source_number}] {citation}")


if __name__ == "__main__":
    main()
