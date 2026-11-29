from __future__ import annotations

from pathlib import Path

import pytest

from advanced_rag.ingestion.loaders import SUPPORTED_DOCUMENT_EXTENSIONS
from advanced_rag.ui.uploads import save_uploaded_document


@pytest.mark.parametrize("extension", sorted(SUPPORTED_DOCUMENT_EXTENSIONS))
def test_save_uploaded_document_sanitizes_name_and_reuses_identical_upload(
    tmp_path: Path,
    extension: str,
) -> None:
    input_directory = tmp_path / "raw"
    content = f"sample {extension}".encode()
    filename = rf"..\private\my file{extension}"

    saved_path = save_uploaded_document(filename, content, input_directory)
    repeated_path = save_uploaded_document(filename, content, input_directory)

    assert saved_path.parent == input_directory
    assert saved_path.name.startswith("my_file_")
    assert saved_path.suffix == extension
    assert saved_path.read_bytes() == content
    assert repeated_path == saved_path
    assert list(input_directory.glob(f"*{extension}")) == [saved_path]


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("legacy.doc", b"not supported", "Unsupported file type"),
        ("empty.md", b"", "uploaded document is empty"),
    ],
)
def test_save_uploaded_document_rejects_invalid_uploads(
    tmp_path: Path,
    filename: str,
    content: bytes,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        save_uploaded_document(filename, content, tmp_path)
