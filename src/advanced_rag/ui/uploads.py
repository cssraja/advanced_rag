"""Persistent storage helpers for uploaded documents."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


def save_uploaded_pdf(
    filename: str,
    content: bytes,
    raw_directory: str | Path,
) -> Path:
    """Save an uploaded PDF under a sanitized, content-unique filename."""
    normalized_name = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    original_path = Path(normalized_name)
    if original_path.suffix.casefold() != ".pdf":
        raise ValueError("Only PDF files can be uploaded.")
    if not content:
        raise ValueError("The uploaded PDF is empty.")

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", original_path.stem).strip("._-")
    if not safe_stem:
        safe_stem = "uploaded"
    content_hash = hashlib.sha256(content).hexdigest()[:12]
    destination_directory = Path(raw_directory)
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination = destination_directory / f"{safe_stem}_{content_hash}.pdf"
    if not destination.exists():
        destination.write_bytes(content)
    return destination
