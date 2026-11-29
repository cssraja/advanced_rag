"""Command-line entry point for extracting configured source documents."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

import yaml

from advanced_rag.ingestion.loaders import Document
from advanced_rag.ingestion.service import ingest_documents, load_document_directory


def _load_configured_documents(
    config_path: Path,
    input_directory: Path,
    *,
    ocr: bool,
) -> Iterator[Document]:
    """Yield extracted local documents; configured websites are not fetched."""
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

    yield from load_document_directory(input_directory, ocr=ocr)


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Extract text from supported documents in data/raw."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "sources.yaml",
    )
    parser.add_argument(
        "--input-directory",
        "--pdf-directory",
        dest="input_directory",
        type=Path,
        default=project_root / "data" / "raw",
        help="Directory containing documents to index.",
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
        help="Maximum chunk size in characters (default: 200).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=30,
        help="Overlapping characters between chunks (default: 30).",
    )
    args = parser.parse_args()

    summary = ingest_documents(
        _load_configured_documents(args.config, args.input_directory, ocr=args.ocr),
        output_path=args.output,
        index_directory=args.index_directory,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"Wrote {summary.chunk_count} chunks to {summary.output_path}")
    print(f"Indexed {summary.indexed_count} chunks in {summary.index_directory}")


if __name__ == "__main__":
    main()
