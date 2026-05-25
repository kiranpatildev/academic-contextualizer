"""Main CLI application for the AI Study Assistant project."""

from __future__ import annotations

import os
from pathlib import Path

from ai_module import GeminiStudyAssistant
from study_pipeline import build_question_context, build_quiz_context, build_study_document


def get_pdf_path() -> Path | None:
    """Prompt the user for a PDF path and validate that it exists."""
    while True:
        try:
            user_input = input('Enter the path to your PDF study notes (or "q" to quit): ').strip().strip('"')
        except (EOFError, KeyboardInterrupt):
            print("\nInput cancelled.")
            return None

        if user_input.lower() in {"q", "quit", "exit"}:
            return None

        pdf_path = Path(user_input)

        if not pdf_path.exists():
            print("File not found. Please try again.\n")
            continue

        if pdf_path.suffix.lower() != ".pdf":
            print("Please provide a PDF file.\n")
            continue

        return pdf_path


def display_keywords(keywords: list[tuple[str, float]]) -> None:
    """Print the extracted top keywords in a readable format."""
    print("\nTop keywords from the notes:")
    for index, (keyword, score) in enumerate(keywords, start=1):
        print(f"{index}. {keyword} ({score:.4f})")


def build_assistant() -> GeminiStudyAssistant | None:
    """Create a Gemini assistant instance when configuration is available."""
    try:
        return GeminiStudyAssistant()
    except Exception as exc:
        print(f"Gemini is not ready: {exc}")
        return None


def handle_question_flow(assistant: GeminiStudyAssistant, chunks: list[str]) -> None:
    """Ask the user for a question, retrieve relevant chunks, and print the answer."""
    try:
        question = input("\nEnter your question: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nQuestion entry cancelled.")
        return

    if not question:
        print("Question cannot be empty.")
        return

    retrieval = build_question_context(question, chunks, top_k=3)
    if not retrieval.relevant_chunks:
        print("No relevant study content could be found for that question.")
        return

    print("\nUsing the most relevant note sections for the answer...\n")
    try:
        answer = assistant.answer_question(context=retrieval.context, question=question)
    except Exception as exc:  # pragma: no cover - runtime/API errors vary.
        print(f"Gemini request failed: {exc}")
        return

    print("Answer:")
    print(answer)


def handle_quiz_flow(assistant: GeminiStudyAssistant, chunks: list[str]) -> None:
    """Generate practice questions from a reduced, informative note context."""
    context = build_quiz_context(chunks, max_chunks=3)
    if not context:
        print("Unable to build quiz context from the extracted notes.")
        return

    print("\nGenerating practice questions from selected note sections...\n")
    try:
        questions = assistant.generate_questions(context=context)
    except Exception as exc:  # pragma: no cover - runtime/API errors vary.
        print(f"Gemini request failed: {exc}")
        return

    print("Practice Questions:")
    print(questions)


def print_menu() -> None:
    """Display the main action menu."""
    print("\nChoose an option:")
    print("1. Ask a question")
    print("2. Generate practice questions")
    print("3. Exit")


def main() -> None:
    """Run the CLI workflow for PDF ingestion, retrieval, and Gemini responses."""
    print("AI Study Assistant (Text Mining Based)")
    print("-" * 40)

    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        print("Warning: GEMINI_API_KEY or GOOGLE_API_KEY is not set yet.")
        print("Set it before asking questions or generating quizzes.\n")

    pdf_path = get_pdf_path()
    if pdf_path is None:
        print("Goodbye!")
        return

    try:
        document = build_study_document(pdf_path)
    except Exception as exc:
        print(f"Failed to process PDF: {exc}")
        return

    display_keywords(document.keywords)

    while True:
        print_menu()
        try:
            choice = input('Enter your choice (1/2/3 or "q" to quit): ').strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if choice == "1":
            assistant = build_assistant()
            if not assistant:
                continue
            handle_question_flow(assistant, document.chunks)
            assistant.close()
        elif choice == "2":
            assistant = build_assistant()
            if not assistant:
                continue
            handle_quiz_flow(assistant, document.chunks)
            assistant.close()
        elif choice in {"3", "q", "Q", "quit", "exit"}:
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
