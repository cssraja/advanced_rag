"""Persistent storage helpers for uploaded documents."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from advanced_rag.ingestion.loaders import SUPPORTED_DOCUMENT_EXTENSIONS


def save_uploaded_document(
    filename: str,
    content: bytes,
    input_directory: str | Path,
) -> Path:
    """Save a supported uploaded document under a safe, content-unique filename."""
    normalized_name = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    original_path = Path(normalized_name)
    extension = original_path.suffix.casefold()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))
        raise ValueError(f"Unsupported file type. Supported formats: {supported}.")
    if not content:
        raise ValueError("The uploaded document is empty.")

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", original_path.stem).strip("._-")
    if not safe_stem:
        safe_stem = "uploaded"
    content_hash = hashlib.sha256(content).hexdigest()[:12]
    destination_directory = Path(input_directory)
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination = destination_directory / f"{safe_stem}_{content_hash}{extension}"
    if not destination.exists():
        destination.write_bytes(content)
    return destination
