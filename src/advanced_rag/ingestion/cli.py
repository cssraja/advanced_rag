"""Command-line entry point for extracting configured source documents."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterator

import yaml

from advanced_rag.ingestion.chunking import chunk_documents
from advanced_rag.ingestion.loaders import Document, load_pdf
from advanced_rag.ingestion.pii import mask_pii
from advanced_rag.storage.embeddings import LocalEmbeddings
from advanced_rag.storage.vector_store import ChromaVectorStore


def _load_configured_documents(
    config_path: Path,
    pdf_directory: Path,
    *,
    ocr: bool,
) -> Iterator[Document]:
    """Yield extracted PDFs; configured websites are not fetched by this CLI."""
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}

    if not isinstance(config, dict):
        raise ValueError(f"Source config must contain a YAML mapping: {config_path}")
    websites = config.get("websites", [])
    if not isinstance(websites, list) or not all(
        isinstance(url, str) for url in websites
    ):
        raise ValueError(
            "'websites' in the source config must be a list of URL strings."
        )

    for pdf_path in sorted(pdf_directory.glob("*.pdf")):
        yield from load_pdf(pdf_path, ocr=ocr)


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Extract text from PDFs in data/raw.")
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "sources.yaml",
    )
    parser.add_argument(
        "--pdf-directory",
        type=Path,
        default=project_root / "data" / "raw",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data" / "processed" / "documents.jsonl",
    )
    parser.add_argument(
        "--index-directory",
        type=Path,
        default=project_root / "data" / "index",
    )
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-small-en-v1.5",
        help="Local FastEmbed model to use.",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="OCR every PDF page, including pages without selectable text (requires Tesseract).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200,
        help="Maximum chunk size in characters (default: 1200).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=30,
        help="Overlapping characters between chunks (default: 200).",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    chunks = list(
        chunk_documents(
            (
                replace(document, text=mask_pii(document.text))
                for document in _load_configured_documents(
                    args.config,
                    args.pdf_directory,
                    ocr=args.ocr,
                )
            ),
            chunk_size=args.chunk_size,
            overlap=args.chunk_overlap,
        )
    )
    if not chunks:
        raise ValueError(
            "No text chunks were found. Check the configured website URLs and PDF "
            "directory. For PDFs without selectable text, install Tesseract and "
            "rerun with --ocr."
        )

    with args.output.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            output_file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    # Initialize the local model only after confirming there is text to embed.
    embedder = LocalEmbeddings(model_name=args.embedding_model)
    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
    vector_store = ChromaVectorStore(args.index_directory)
    vector_store.replace_documents(chunks, embeddings)
    print(f"Wrote {len(chunks)} chunks to {args.output}")
    print(f"Indexed {vector_store.count} chunks in {args.index_directory}")


if __name__ == "__main__":
    main()
