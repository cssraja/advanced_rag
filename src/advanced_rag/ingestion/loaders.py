"""Load text and source metadata from PDFs and individual web pages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import pymupdf
import requests
from bs4 import BeautifulSoup

_USER_AGENT = "advanced-rag/0.1"
_ROBOTS_MAX_BYTES = 512 * 1024
_PAGE_MAX_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class Document:
    """Extracted source text with metadata for later retrieval and citations."""

    text: str
    source: str
    metadata: dict[str, str | int]


def load_pdf(path: str | Path, *, ocr: bool = False) -> list[Document]:
    """Extract one document per non-empty PDF page, including detected tables.

    Set ``ocr=True`` to OCR page content, including text embedded in images.
    OCR requires Tesseract to be installed separately.
    """
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    documents: list[Document] = []
    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            if ocr:
                text_page = page.get_textpage_ocr(language="eng", dpi=150, full=True)
                page_text = page.get_text("text", textpage=text_page, sort=True).strip()
            else:
                page_text = page.get_text("text", sort=True).strip()

            table_text: list[str] = []
            for table in page.find_tables().tables:
                rows = table.extract()
                rendered_rows = [
                    " | ".join((cell or "").strip() for cell in row).strip()
                    for row in rows
                ]
                rendered_rows = [row for row in rendered_rows if row.strip(" |")]
                if rendered_rows:
                    table_text.append("\n".join(rendered_rows))

            content = "\n\n".join(part for part in [page_text, *table_text] if part)
            if content:
                documents.append(
                    Document(
                        text=content,
                        source=str(pdf_path.resolve()),
                        metadata={
                            "page": page_number,
                            "citation": f"{pdf_path.name}, p. {page_number}",
                        },
                    )
                )
    return documents


def _validate_web_url(url: str) -> tuple[str, str]:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Website URL must be an absolute http:// or https:// URL.")
    if parsed.username or parsed.password:
        raise ValueError("Website URLs must not contain embedded credentials.")

    robots_url = urlunsplit((parsed.scheme, parsed.netloc, "/robots.txt", "", ""))
    return url, robots_url


def _fetch_bytes(
    url: str,
    *,
    timeout: float,
    max_bytes: int,
    allow_not_found: bool = False,
) -> tuple[bytes, dict[str, str]] | None:
    response = requests.get(
        url,
        headers={"User-Agent": _USER_AGENT},
        timeout=timeout,
        stream=True,
        allow_redirects=False,
    )
    try:
        if response.status_code == 404 and allow_not_found:
            return None
        if 300 <= response.status_code < 400:
            raise ValueError(
                f"Website redirected while fetching {url}; configure the final URL directly."
            )
        response.raise_for_status()

        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > max_bytes:
            raise ValueError(f"Response from {url} exceeds the {max_bytes}-byte limit.")

        chunks: list[bytes] = []
        total_bytes = 0
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise ValueError(
                    f"Response from {url} exceeds the {max_bytes}-byte limit."
                )
            chunks.append(chunk)
        return b"".join(chunks), dict(response.headers)
    finally:
        response.close()


def load_website(url: str, *, timeout: float = 10.0) -> Document:
    """Extract readable text from one configured web page if robots.txt permits it.

    This function fetches only the supplied URL; it does not crawl linked pages.
    """
    page_url, robots_url = _validate_web_url(url)
    robots_response = _fetch_bytes(
        robots_url,
        timeout=timeout,
        max_bytes=_ROBOTS_MAX_BYTES,
        allow_not_found=True,
    )
    if robots_response is not None:
        robots_body, _ = robots_response
        robots = RobotFileParser(robots_url)
        robots.parse(robots_body.decode("utf-8", errors="replace").splitlines())
        if not robots.can_fetch(_USER_AGENT, page_url):
            raise PermissionError(f"robots.txt disallows fetching {page_url}")

    page_response = _fetch_bytes(
        page_url,
        timeout=timeout,
        max_bytes=_PAGE_MAX_BYTES,
    )
    if page_response is None:
        raise RuntimeError(f"Could not fetch website page: {page_url}")
    body, headers = page_response
    content_type = headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    if content_type not in {"text/html", "application/xhtml+xml"}:
        raise ValueError(
            f"Expected an HTML page at {page_url}, received {content_type or 'unknown content'}."
        )

    soup = BeautifulSoup(body, "html.parser")
    for element in soup(
        ["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]
    ):
        element.decompose()

    content = soup.find("main") or soup.find("article") or soup.body or soup
    text = "\n".join(line.strip() for line in content.stripped_strings if line.strip())
    if not text:
        raise ValueError(f"No readable text found at {page_url}")

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    citation = f"{title} ({page_url})" if title else page_url
    return Document(
        text=text,
        source=page_url,
        metadata={"title": title, "citation": citation},
    )
