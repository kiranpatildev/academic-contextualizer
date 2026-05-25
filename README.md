# AI Study Assistant

This project is a Python study assistant with a Streamlit frontend. It reads a PDF of study notes, extracts text, applies TF-IDF based text mining, retrieves the most relevant chunks for a question, and then uses Gemini to answer questions or generate practice questions.

## Features

- Extracts text from PDF notes using `PyPDF2`
- Splits notes into overlapping text chunks
- Uses TF-IDF to extract top keywords
- Uses TF-IDF plus cosine similarity to find the most relevant chunks for a user question
- Sends only the top relevant chunks to Gemini instead of the full PDF
- Generates 5 practice questions from selected informative chunks
- Includes a Streamlit interface for uploads, keyword review, and revision workflows

## Project Structure

```text
ai-study-assistant/
|-- app.py
|-- streamlit_app.py
|-- study_pipeline.py
|-- pdf_utils.py
|-- text_mining.py
|-- ai_module.py
|-- requirements.txt
`-- README.md
```

## How Text Mining Is Used

1. The extracted PDF text is split into overlapping chunks.
2. TF-IDF is applied to the chunks to identify important words.
3. The top keywords are calculated from average TF-IDF scores.
4. When a user asks a question, the question and chunks are vectorized with TF-IDF.
5. Cosine similarity is used to rank chunks by relevance.
6. Only the top matching chunks are passed to Gemini.

This keeps the system focused, efficient, and aligned with the goal of avoiding full-document prompts.

## Requirements

- Python 3.10+
- A Gemini API key

## Setup

1. Open a terminal inside the project folder:

   ```powershell
   cd ai-study-assistant
   ```

2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Add your Gemini API key to the `.env` file in the project root:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

5. You can also set it directly in PowerShell:

   ```powershell
   $env:GEMINI_API_KEY="your_api_key_here"
   ```

## Run The Frontend

```powershell
streamlit run streamlit_app.py
```

Then open the local URL shown in the terminal, upload a PDF, and start asking questions.

## Optional CLI Mode

If you still want the terminal workflow, you can run:

```powershell
python app.py
```

## Example Workflow

1. Start the Streamlit app.
2. Upload a PDF file containing study notes.
3. Review the extracted keywords and study metrics.
4. Ask a study question in the Q&A panel.
5. The app retrieves the most relevant chunks using TF-IDF and cosine similarity.
6. Gemini answers the question using only the retrieved context.
7. Generate exam-style practice questions from the most informative chunks.

## Notes

- If a PDF contains only scanned images and no embedded text, extraction may fail or return very little content.
- The frontend uses the supported `google-genai` SDK instead of the deprecated `google-generativeai` package.
- Answers and practice questions are generated from a reduced context, not the entire PDF.
