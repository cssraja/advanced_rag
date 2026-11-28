from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
import pytest

from advanced_rag.ingestion.loaders import load_pdf, load_website


def test_load_pdf_extracts_page_text_and_page_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "A sample paragraph")
        pdf.save(pdf_path)

    documents = load_pdf(pdf_path)

    assert len(documents) == 1
    assert "A sample paragraph" in documents[0].text
    assert documents[0].metadata["page"] == 1
    assert documents[0].metadata["citation"] == "sample.pdf, p. 1"
    assert documents[0].source == str(pdf_path.resolve())


def test_load_pdf_raises_for_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "missing.pdf")


def test_load_website_checks_robots_and_extracts_main_content() -> None:
    robots_response = Mock(
        status_code=200,
        headers={"Content-Type": "text/plain"},
        iter_content=Mock(return_value=[b"User-agent: *\nAllow: /\n"]),
    )
    page_response = Mock(
        status_code=200,
        headers={"Content-Type": "text/html; charset=utf-8"},
        iter_content=Mock(
            return_value=[
                b"<html><head><title>Test page</title></head>"
                b"<body><nav>Navigation</nav><main><h1>Useful text</h1>"
                b"<p>Page content</p><script>hidden()</script></main></body></html>"
            ]
        ),
    )

    with patch(
        "advanced_rag.ingestion.loaders.requests.get",
        side_effect=[robots_response, page_response],
    ):
        document = load_website("https://example.com/guide")

    assert document.metadata["title"] == "Test page"
    assert document.metadata["citation"] == "Test page (https://example.com/guide)"
    assert "Useful text" in document.text
    assert "Page content" in document.text
    assert "Navigation" not in document.text
    assert "hidden()" not in document.text
    assert document.source == "https://example.com/guide"


def test_load_website_rejects_pages_disallowed_by_robots() -> None:
    robots_response = Mock(
        status_code=200,
        headers={"Content-Type": "text/plain"},
        iter_content=Mock(return_value=[b"User-agent: *\nDisallow: /private\n"]),
    )

    with (
        patch(
            "advanced_rag.ingestion.loaders.requests.get",
            return_value=robots_response,
        ) as get,
        pytest.raises(PermissionError),
    ):
        load_website("https://example.com/private/page")

    assert get.call_count == 1


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "ftp://example.com/page", "https://user:pass@example.com/"],
)
def test_load_website_rejects_unsupported_or_credentialed_urls(url: str) -> None:
    with pytest.raises(ValueError):
        load_website(url)
