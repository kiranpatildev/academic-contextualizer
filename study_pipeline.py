"""Shared study-document pipeline for the CLI and Streamlit frontend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from pdf_utils import extract_text_from_pdf
from text_mining import (
    extract_top_keywords,
    get_relevant_chunks,
    select_informative_chunks,
    split_text_into_chunks,
)

PdfSource = str | Path | bytes | BinaryIO


@dataclass(slots=True)
class StudyDocument:
    """Processed study material derived from a PDF source."""

    source_name: str
    text: str
    chunks: list[str]
    keywords: list[tuple[str, float]]


@dataclass(slots=True)
class RetrievalResult:
    """Relevant chunks selected for a user question."""

    context: str
    relevant_chunks: list[tuple[str, float]]


def _resolve_source_name(pdf_source: PdfSource, source_name: str | None = None) -> str:
    """Build a friendly label for the processed PDF."""
    if source_name:
        return source_name

    if isinstance(pdf_source, Path):
        return pdf_source.name

    if isinstance(pdf_source, str):
        return Path(pdf_source).name

    return "Uploaded PDF"


def build_study_document(
    pdf_source: PdfSource,
    source_name: str | None = None,
    chunk_size: int = 220,
    overlap: int = 40,
    keyword_count: int = 10,
) -> StudyDocument:
    """Extract text and build the chunk and keyword view used by the app."""
    text = extract_text_from_pdf(pdf_source)
    if not text.strip():
        raise ValueError("No readable text was extracted from the PDF.")

    chunks = split_text_into_chunks(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError("Unable to create text chunks from the PDF content.")

    keywords = extract_top_keywords(chunks, top_n=keyword_count)
    return StudyDocument(
        source_name=_resolve_source_name(pdf_source, source_name=source_name),
        text=text,
        chunks=chunks,
        keywords=keywords,
    )


def build_quiz_context(chunks: list[str], max_chunks: int = 3) -> str:
    """Build a reduced context for quiz generation using informative chunks only."""
    informative_chunks = select_informative_chunks(chunks, top_k=max_chunks)
    return "\n\n".join(informative_chunks)


def build_question_context(
    question: str,
    chunks: list[str],
    top_k: int = 3,
) -> RetrievalResult:
    """Build the retrieval context used to answer a user question."""
    relevant_chunks = get_relevant_chunks(question, chunks, top_k=top_k)
    if not relevant_chunks:
        return RetrievalResult(context="", relevant_chunks=[])

    context = "\n\n".join(chunk for chunk, _score in relevant_chunks)
    return RetrievalResult(context=context, relevant_chunks=relevant_chunks)
