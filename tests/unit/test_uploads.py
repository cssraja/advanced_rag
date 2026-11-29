from __future__ import annotations

from pathlib import Path

import pytest

from advanced_rag.ui.uploads import save_uploaded_pdf


def test_save_uploaded_pdf_sanitizes_name_and_reuses_identical_upload(
    tmp_path: Path,
) -> None:
    raw_directory = tmp_path / "raw"
    content = b"%PDF-1.7 sample"

    saved_path = save_uploaded_pdf(r"..\private\my file.pdf", content, raw_directory)
    repeated_path = save_uploaded_pdf(
        r"..\private\my file.pdf",
        content,
        raw_directory,
    )

    assert saved_path.parent == raw_directory
    assert saved_path.name.startswith("my_file_")
    assert saved_path.suffix == ".pdf"
    assert saved_path.read_bytes() == content
    assert repeated_path == saved_path
    assert list(raw_directory.glob("*.pdf")) == [saved_path]


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("notes.txt", b"not a pdf", "Only PDF files"),
        ("empty.pdf", b"", "uploaded PDF is empty"),
    ],
)
def test_save_uploaded_pdf_rejects_invalid_uploads(
    tmp_path: Path,
    filename: str,
    content: bytes,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        save_uploaded_pdf(filename, content, tmp_path)
