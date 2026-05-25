"""Utilities for extracting text from PDF files."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from PyPDF2 import PdfReader


PdfSource = str | Path | bytes | BinaryIO


def _get_pdf_reader_source(pdf_source: PdfSource) -> str | BinaryIO:
    """Normalize a supported PDF input into a PdfReader-compatible source."""
    if isinstance(pdf_source, (str, Path)):
        return str(pdf_source)

    if isinstance(pdf_source, bytes):
        return BytesIO(pdf_source)

    if hasattr(pdf_source, "read"):
        if hasattr(pdf_source, "seek"):
            pdf_source.seek(0)
        return pdf_source

    raise TypeError("pdf_source must be a path, bytes, or a readable binary stream.")


def extract_text_from_pdf(pdf_source: PdfSource) -> str:
    """Extract and clean text from each page in a PDF file."""
    reader = PdfReader(_get_pdf_reader_source(pdf_source))
    extracted_pages: list[str] = []

    for page in reader.pages:
        # PyPDF2 may return None for image-only pages, so we normalize that case.
        page_text = page.extract_text() or ""
        cleaned_page = " ".join(page_text.split())
        if cleaned_page:
            extracted_pages.append(cleaned_page)

    return "\n".join(extracted_pages)
