"""Gemini API integration for answering questions and generating quizzes."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from google import genai


load_dotenv()


class GeminiStudyAssistant:
    """Thin wrapper around the Gemini API for study-related tasks."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: str | None = None,
    ) -> None:
        """Configure the Gemini client from environment variables."""
        resolved_api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_api_key:
            raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY before using Gemini.")

        self.client = genai.Client(api_key=resolved_api_key)
        self.model_name = model_name

    def answer_question(self, context: str, question: str) -> str:
        """Answer a question using only the retrieved context."""
        prompt = (
            "Answer the question using only the study context below.\n"
            "If the answer is not supported by the context, say that clearly.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )
        return self._generate_text(prompt)

    def generate_questions(self, context: str) -> str:
        """Generate five exam-style questions from a reduced study context."""
        prompt = (
            "Create 5 exam-style practice questions from the study context below.\n"
            "Keep them clear, varied, and useful for revision.\n\n"
            f"Study context:\n{context}"
        )
        return self._generate_text(prompt)

    def close(self) -> None:
        """Close the underlying API client."""
        self.client.close()

    def _generate_text(self, prompt: str) -> str:
        """Generate text with the configured Gemini model."""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return self._extract_response_text(response)

    def _extract_response_text(self, response: object) -> str:
        """Return plain text from a Gemini response object."""
        text = getattr(response, "text", "")
        if text:
            return text.strip()
        raise ValueError("No text was returned by the Gemini API.")
