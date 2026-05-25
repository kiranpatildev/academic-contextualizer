"""Streamlit frontend for the AI Study Assistant."""

from __future__ import annotations

import os
from html import escape

import streamlit as st

from ai_module import GeminiStudyAssistant
from study_pipeline import build_question_context, build_quiz_context, build_study_document


st.set_page_config(
    page_title="AI Study Assistant",
    page_icon=":books:",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    :root {
        --bg: #f4efe4;
        --panel: rgba(255, 252, 246, 0.84);
        --line: rgba(51, 43, 29, 0.12);
        --text: #21190f;
        --muted: #625749;
        --accent: #d36a31;
        --accent-deep: #8e4121;
        --accent-soft: #f6d9c7;
        --sage: #486258;
        --shadow: 0 24px 60px rgba(68, 45, 18, 0.12);
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(211, 106, 49, 0.18), transparent 36%),
            radial-gradient(circle at top right, rgba(72, 98, 88, 0.16), transparent 32%),
            linear-gradient(180deg, #fbf7ef 0%, var(--bg) 44%, #efe4d3 100%);
        color: var(--text);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    h1, h2, h3 {
        font-family: Georgia, "Times New Roman", serif;
        color: var(--text);
        letter-spacing: -0.02em;
    }

    p, li, div, label, input, textarea {
        font-family: "Trebuchet MS", "Segoe UI", sans-serif;
    }

    .hero-card, .panel-card, .metric-card {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 24px;
        box-shadow: var(--shadow);
        backdrop-filter: blur(10px);
    }

    .hero-card {
        padding: 1.6rem 1.6rem 1.35rem 1.6rem;
        margin-bottom: 1rem;
        position: relative;
        overflow: hidden;
    }

    .hero-card::after {
        content: "";
        position: absolute;
        inset: auto -60px -80px auto;
        width: 220px;
        height: 220px;
        border-radius: 999px;
        background: linear-gradient(135deg, rgba(211, 106, 49, 0.18), rgba(72, 98, 88, 0.08));
    }

    .eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.18em;
        font-size: 0.76rem;
        color: var(--accent-deep);
        font-weight: 700;
        margin-bottom: 0.65rem;
    }

    .hero-title {
        font-size: clamp(2rem, 4vw, 3.3rem);
        line-height: 1.02;
        margin: 0 0 0.65rem 0;
        max-width: 9.5em;
    }

    .hero-copy {
        color: var(--muted);
        font-size: 1rem;
        max-width: 50rem;
        line-height: 1.6;
        margin-bottom: 0;
    }

    .metric-row {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 1rem 0 1.15rem 0;
    }

    .metric-card {
        padding: 1rem 1.1rem;
    }

    .metric-label {
        color: var(--muted);
        font-size: 0.88rem;
        margin-bottom: 0.35rem;
    }

    .metric-value {
        font-size: 1.75rem;
        font-family: Georgia, "Times New Roman", serif;
    }

    .panel-card {
        padding: 1.15rem 1.2rem;
        margin-bottom: 1rem;
    }

    .section-title {
        font-size: 1.12rem;
        margin-bottom: 0.85rem;
    }

    .keyword-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }

    .keyword-pill {
        border: 1px solid rgba(211, 106, 49, 0.18);
        background: linear-gradient(180deg, rgba(255, 250, 240, 0.96), rgba(246, 217, 199, 0.74));
        border-radius: 999px;
        padding: 0.45rem 0.78rem;
        color: var(--accent-deep);
        font-size: 0.92rem;
        font-weight: 700;
    }

    .chunk-card {
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 0.9rem 0.95rem;
        background: rgba(255, 255, 255, 0.7);
        margin-bottom: 0.8rem;
    }

    .chunk-score {
        color: var(--sage);
        font-size: 0.84rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.35rem;
        font-weight: 700;
    }

    .sidebar-note {
        color: var(--muted);
        line-height: 1.6;
        font-size: 0.93rem;
    }

    @media (max-width: 900px) {
        .metric-row {
            grid-template-columns: 1fr;
        }
    }
</style>
"""


def render_shell() -> None:
    """Render the app chrome and introduction."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <section class="hero-card">
            <div class="eyebrow">Focused Revision Workspace</div>
            <h1 class="hero-title">Turn dense PDF notes into answers, keywords, and practice questions.</h1>
            <p class="hero-copy">
                Upload study notes, let the app extract the strongest concepts with TF-IDF,
                and then use Gemini only on the most relevant sections instead of the full document.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def process_pdf(upload_bytes: bytes, source_name: str) -> dict[str, object]:
    """Cache PDF parsing so the UI stays responsive between interactions."""
    document = build_study_document(upload_bytes, source_name=source_name)
    return {
        "source_name": document.source_name,
        "text": document.text,
        "chunks": document.chunks,
        "keywords": document.keywords,
    }


def word_count(text: str) -> int:
    """Return a simple word count for summary metrics."""
    return len(text.split())


def get_api_key(sidebar_value: str) -> str | None:
    """Resolve an API key from manual input or environment variables."""
    return sidebar_value.strip() or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def render_document_summary(document: dict[str, object]) -> None:
    """Show quick stats and extracted keywords for the active PDF."""
    text = str(document["text"])
    chunks = list(document["chunks"])
    keywords = list(document["keywords"])
    source_name = escape(str(document["source_name"]))

    st.markdown(
        f"""
        <div class="metric-row">
            <div class="metric-card">
                <div class="metric-label">Source</div>
                <div class="metric-value" style="font-size:1.2rem;">{source_name}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Words Extracted</div>
                <div class="metric-value">{word_count(text)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Study Chunks</div>
                <div class="metric-value">{len(chunks)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    keyword_html = "".join(
        f'<span class="keyword-pill">{keyword} <span style="opacity:0.7;">{score:.3f}</span></span>'
        for keyword, score in keywords
    )
    st.markdown(
        f"""
        <section class="panel-card">
            <div class="section-title">Top Keywords</div>
            <div class="keyword-wrap">{keyword_html or '<span class="sidebar-note">No keywords available.</span>'}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def ask_question(
    api_key: str,
    model_name: str,
    question: str,
    chunks: list[str],
    top_k: int,
) -> tuple[str, list[tuple[str, float]]]:
    """Run retrieval and Gemini generation for a user question."""
    retrieval = build_question_context(question=question, chunks=chunks, top_k=top_k)
    if not retrieval.context:
        raise ValueError("No relevant study content was found for that question.")

    assistant = GeminiStudyAssistant(model_name=model_name, api_key=api_key)
    try:
        answer = assistant.answer_question(context=retrieval.context, question=question)
    finally:
        assistant.close()
    return answer, retrieval.relevant_chunks


def generate_quiz(api_key: str, model_name: str, chunks: list[str], max_chunks: int) -> str:
    """Generate practice questions from the most informative study chunks."""
    context = build_quiz_context(chunks=chunks, max_chunks=max_chunks)
    if not context:
        raise ValueError("Unable to build quiz context from the extracted notes.")

    assistant = GeminiStudyAssistant(model_name=model_name, api_key=api_key)
    try:
        return assistant.generate_questions(context=context)
    finally:
        assistant.close()


def main() -> None:
    """Render the Streamlit study assistant."""
    render_shell()

    with st.sidebar:
        st.markdown("## Study Setup")
        api_key_input = st.text_input(
            "Gemini API key",
            type="password",
            placeholder="Paste a key here or use .env",
        )
        model_name = st.selectbox(
            "Gemini model",
            options=["gemini-2.5-flash", "gemini-2.5-pro"],
            index=0,
        )
        top_k = st.slider("Chunks for answers", min_value=1, max_value=5, value=3)
        quiz_chunk_count = st.slider("Chunks for quiz generation", min_value=1, max_value=5, value=3)
        api_key_status = "Connected through env or manual key." if get_api_key(api_key_input) else "Add an API key to unlock Gemini responses."
        st.markdown(f"<p class='sidebar-note'>{api_key_status}</p>", unsafe_allow_html=True)

    upload = st.file_uploader("Upload a PDF of your study notes", type=["pdf"])
    if not upload:
        st.info("Upload a PDF to unlock keyword extraction, study Q&A, and practice question generation.")
        return

    with st.spinner("Extracting text and mapping the study material..."):
        document = process_pdf(upload.getvalue(), upload.name)

    render_document_summary(document)

    left_col, right_col = st.columns([1.2, 0.8], gap="large")

    with left_col:
        st.markdown("<section class='panel-card'><div class='section-title'>Ask About Your Notes</div></section>", unsafe_allow_html=True)
        question = st.text_area(
            "Question",
            placeholder="Explain the main idea of chapter 2 in simple terms.",
            height=120,
            label_visibility="collapsed",
        )
        if st.button("Generate Answer", use_container_width=True):
            api_key = get_api_key(api_key_input)
            if not api_key:
                st.error("Add a Gemini API key in the sidebar or .env before asking questions.")
            elif not question.strip():
                st.warning("Enter a question first.")
            else:
                try:
                    with st.spinner("Retrieving the best note sections and asking Gemini..."):
                        answer, relevant_chunks = ask_question(
                            api_key=api_key,
                            model_name=model_name,
                            question=question,
                            chunks=list(document["chunks"]),
                            top_k=top_k,
                        )
                    st.success("Answer ready.")
                    st.markdown("### Answer")
                    st.write(answer)
                    with st.expander("See the retrieved note sections"):
                        for index, (chunk, score) in enumerate(relevant_chunks, start=1):
                            safe_chunk = escape(chunk)
                            st.markdown(
                                f"""
                                <div class="chunk-card">
                                    <div class="chunk-score">Chunk {index} | relevance {score:.3f}</div>
                                    <div>{safe_chunk}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                except Exception as exc:
                    st.error(f"Unable to answer the question: {exc}")

    with right_col:
        st.markdown("<section class='panel-card'><div class='section-title'>Revision Drill</div></section>", unsafe_allow_html=True)
        st.write(
            "Generate a short practice set from the most informative parts of the document. "
            "This keeps the quiz grounded in the notes instead of the whole PDF."
        )
        if st.button("Create Practice Questions", use_container_width=True):
            api_key = get_api_key(api_key_input)
            if not api_key:
                st.error("Add a Gemini API key in the sidebar or .env before generating a quiz.")
            else:
                try:
                    with st.spinner("Building a focused quiz from your notes..."):
                        quiz = generate_quiz(
                            api_key=api_key,
                            model_name=model_name,
                            chunks=list(document["chunks"]),
                            max_chunks=quiz_chunk_count,
                        )
                    st.markdown("### Practice Questions")
                    st.write(quiz)
                except Exception as exc:
                    st.error(f"Unable to generate practice questions: {exc}")

        with st.expander("Preview extracted study text"):
            preview_text = str(document["text"])[:2500]
            st.write(preview_text if preview_text else "No preview available.")


if __name__ == "__main__":
    main()
