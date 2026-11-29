from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
import pytest
from docx import Document as WordDocument
from openpyxl import Workbook
from pptx import Presentation
from pptx.util import Inches

from advanced_rag.ingestion.loaders import load_document, load_pdf, load_website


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


@pytest.mark.parametrize(
    ("extension", "text"),
    [
        (".md", "# Markdown heading\nUseful markdown text."),
        (".txt", "Useful plain text."),
    ],
)
def test_load_document_extracts_utf8_text_files(
    tmp_path: Path,
    extension: str,
    text: str,
) -> None:
    path = tmp_path / f"notes{extension}"
    path.write_text(text, encoding="utf-8")

    documents = load_document(path)

    assert len(documents) == 1
    assert documents[0].text == text
    assert documents[0].metadata["citation"] == path.name
    assert documents[0].source == str(path.resolve())


def test_load_document_extracts_html_without_navigation_or_scripts(
    tmp_path: Path,
) -> None:
    path = tmp_path / "guide.html"
    path.write_text(
        "<html><head><title>Guide</title></head><body><nav>Menu</nav>"
        "<main><h1>Useful content</h1><script>hidden()</script></main></body></html>",
        encoding="utf-8",
    )

    document = load_document(path)[0]

    assert "Useful content" in document.text
    assert "Menu" not in document.text
    assert "hidden()" not in document.text
    assert document.metadata["title"] == "Guide"
    assert document.metadata["citation"] == "Guide (guide.html)"


def test_load_document_extracts_csv_rows(tmp_path: Path) -> None:
    path = tmp_path / "records.csv"
    path.write_text('name,city\n"Ada, A.",London\n', encoding="utf-8")

    document = load_document(path)[0]

    assert document.text == "name | city\nAda, A. | London"


def test_load_document_extracts_docx_paragraphs_and_tables(tmp_path: Path) -> None:
    path = tmp_path / "report.docx"
    word_document = WordDocument()
    word_document.add_paragraph("Word paragraph")
    table = word_document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    word_document.save(path)

    document = load_document(path)[0]

    assert "Word paragraph" in document.text
    assert "Name | Value" in document.text
    assert document.metadata["citation"] == "report.docx"


def test_load_document_extracts_powerpoint_slides(tmp_path: Path) -> None:
    path = tmp_path / "presentation.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    text_box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    text_box.text = "Quarterly results"
    table = slide.shapes.add_table(
        1,
        2,
        Inches(1),
        Inches(2),
        Inches(4),
        Inches(1),
    ).table
    table.cell(0, 0).text = "Revenue"
    table.cell(0, 1).text = "100"
    presentation.save(path)

    document = load_document(path)[0]

    assert "Quarterly results" in document.text
    assert "Revenue | 100" in document.text
    assert document.metadata["slide"] == 1
    assert document.metadata["citation"] == "presentation.pptx, slide 1"


def test_load_document_extracts_excel_sheets(tmp_path: Path) -> None:
    path = tmp_path / "workbook.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Summary"
    worksheet.append(["Metric", "Value"])
    worksheet.append(["Users", 12])
    workbook.save(path)

    document = load_document(path)[0]

    assert document.text == "Metric | Value\nUsers | 12"
    assert document.metadata["sheet"] == "Summary"
    assert document.metadata["citation"] == "workbook.xlsx, sheet Summary"


def test_load_document_rejects_unsupported_extensions(tmp_path: Path) -> None:
    path = tmp_path / "legacy.doc"
    path.write_text("Unsupported format", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document format"):
        load_document(path)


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
