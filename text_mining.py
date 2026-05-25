"""Text mining helpers for chunking, TF-IDF keywords, and similarity search."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def normalize_text(text: str) -> str:
    """Lowercase text, remove non-alphanumeric noise, and normalize whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def remove_stopwords(text: str) -> str:
    """Remove English stopwords from a text string."""
    words = normalize_text(text).split()
    filtered_words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return " ".join(filtered_words)


def split_text_into_chunks(text: str, chunk_size: int = 200, overlap: int = 30) -> list[str]:
    """Split text into overlapping word chunks for retrieval."""
    cleaned_text = " ".join(text.split())
    words = cleaned_text.split()

    if not words:
        return []

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[str] = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            continue
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break

    return chunks


def _build_vectorizer() -> TfidfVectorizer:
    """Create a shared TF-IDF vectorizer configuration."""
    return TfidfVectorizer(stop_words="english", lowercase=True)


def extract_top_keywords(chunks: Iterable[str], top_n: int = 10) -> list[tuple[str, float]]:
    """Extract top keywords by averaging TF-IDF scores across chunks."""
    chunk_list = [remove_stopwords(chunk) for chunk in chunks if chunk.strip()]
    if not chunk_list:
        return []

    vectorizer = _build_vectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform(chunk_list)
    except ValueError:
        return []

    mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    feature_names = np.array(vectorizer.get_feature_names_out())

    top_indices = mean_scores.argsort()[::-1][:top_n]
    return [(feature_names[index], float(mean_scores[index])) for index in top_indices]


def get_relevant_chunks(
    question: str,
    chunks: list[str],
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Return the most relevant chunks for a question using cosine similarity."""
    if not question.strip() or not chunks:
        return []

    processed_chunks = [remove_stopwords(chunk) for chunk in chunks]
    processed_question = remove_stopwords(question)

    vectorizer = _build_vectorizer()
    try:
        chunk_vectors = vectorizer.fit_transform(processed_chunks)
    except ValueError:
        return []
    question_vector = vectorizer.transform([processed_question])

    similarities = cosine_similarity(question_vector, chunk_vectors).flatten()
    top_indices = similarities.argsort()[::-1][:top_k]

    results: list[tuple[str, float]] = []
    for index in top_indices:
        score = float(similarities[index])
        if score > 0:
            results.append((chunks[index], score))

    return results


def select_informative_chunks(chunks: list[str], top_k: int = 3) -> list[str]:
    """Select high-information chunks for quiz generation without sending the full PDF."""
    if not chunks:
        return []

    processed_chunks = [remove_stopwords(chunk) for chunk in chunks if chunk.strip()]
    if not processed_chunks:
        return chunks[:top_k]

    vectorizer = _build_vectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform(processed_chunks)
    except ValueError:
        return chunks[:top_k]

    # Row sums provide a simple signal for chunk richness and specificity.
    informativeness = np.asarray(tfidf_matrix.sum(axis=1)).ravel()
    top_indices = informativeness.argsort()[::-1][:top_k]

    ordered_indices = sorted(int(index) for index in top_indices)
    return [chunks[index] for index in ordered_indices]
