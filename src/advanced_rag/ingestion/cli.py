"""Command-line entry point for extracting configured source documents."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import yaml

from advanced_rag.ingestion.chunking import chunk_documents
from advanced_rag.ingestion.loaders import Document, load_pdf, load_website


def _load_configured_documents(
    config_path: Path,
    pdf_directory: Path,
    *,
    ocr: bool,
) -> Iterator[Document]:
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
    for url in websites:
        yield load_website(url)


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Extract text from PDFs in data/raw and URLs in configs/sources.yaml."
    )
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
        "--ocr",
        action="store_true",
        help="OCR PDF pages to include text embedded in images (requires Tesseract).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Maximum chunk size in characters (default: 1200).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Overlapping characters between chunks (default: 200).",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    chunk_count = 0
    with args.output.open("w", encoding="utf-8") as output_file:
        documents = _load_configured_documents(
            args.config, args.pdf_directory, ocr=args.ocr
        )
        for chunk in chunk_documents(
            documents,
            chunk_size=args.chunk_size,
            overlap=args.chunk_overlap,
        ):
            output_file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            chunk_count += 1

    print(f"Wrote {chunk_count} chunks to {args.output}")


if __name__ == "__main__":
    main()
