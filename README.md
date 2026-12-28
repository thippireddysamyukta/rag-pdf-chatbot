# 📄 RAG PDF Chatbot

A **Retrieval-Augmented Generation (RAG)** chatbot built with **Gradio**, **ChromaDB**, **Sentence Transformers**, **PyPDF**, and **Google Gemini (`gemini-2.5-flash`)**. Upload a PDF document, index its contents into a local vector store, and ask grounded questions answered strictly from the document context.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture & RAG Pipeline](#architecture--rag-pipeline)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Notes Before Running](#notes-before-running)
- [License](#license)

---

## Overview

**rag-pdf-chatbot** demonstrates the core components of a local RAG pipeline: extracting text from PDFs with `pypdf`, embedding document chunks with `all-MiniLM-L6-v2`, storing and querying vectors with `chromadb`, and passing the top retrieved chunks (`n_results=3`, capped at 4,000 characters) to Gemini so answers stay anchored to the uploaded PDF.

## Features

- **PDF Text Extraction:** Reads multi-page PDF documents using `pypdf.PdfReader` and skips empty pages safely.
- **Semantic Embeddings:** Encodes text chunks locally using `SentenceTransformer('all-MiniLM-L6-v2')`.
- **In-Memory Vector Store:** Stores chunk embeddings and unique UUIDs inside a ChromaDB collection (`rag_docs`).
- **Fresh Indexing per Upload:** Deletes and recreates the `rag_docs` collection whenever a new PDF is indexed to avoid mixing documents.
- **Context-Grounded Q&A:** Retrieves the top 3 matching chunks (`n_results=3`), truncates context to `4000` characters, and instructs Gemini to answer *only* from that context.
- **Gradio Web Interface:** Provides separate controls for uploading/indexing a PDF, checking indexing status, asking questions, and viewing answers.

## Architecture & RAG Pipeline

```text
Upload PDF ──► Extract Text (pypdf) ──► Chunk Text ──► Embed (all-MiniLM-L6-v2)
                                                               │
                                                               ▼
                                                    ChromaDB ("rag_docs")
                                                               │
User Question ──► Embed Query ──► Similarity Search (top 3) ───┘
                                         │
                                         ▼
                        Context (≤ 4,000 chars) + Prompt
                                         │
                                         ▼
                            Gemini 2.5 Flash Answer
```

## Tech Stack

| Component | Technology |
| --- | --- |
| Language | Python |
| Web Interface | Gradio (`gr.Blocks`) |
| PDF Parsing | `pypdf` (`PdfReader`) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector Database | `chromadb` (in-memory client) |
| LLM | Google Gemini (`google-generativeai`, `gemini-2.5-flash`) |

## Project Structure

```text
rag-pdf-chatbot/
├── LICENSE     # Repository license
├── README.md   # Project documentation
└── app.py      # PDF extraction, ChromaDB indexing, RAG query flow, and Gradio UI
```

## Prerequisites

- Python 3.9+
- A **Google Gemini API key**
- Internet access on first run to download the `all-MiniLM-L6-v2` embedding model

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/thippireddysamyukta/rag-pdf-chatbot.git
   cd rag-pdf-chatbot
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install gradio chromadb pypdf sentence-transformers google-generativeai
   ```

4. **Configure your Gemini API key:**
   Update the API key configuration in `app.py`:
   ```python
   genai.configure(api_key="YOUR_API_KEY_HERE")
   ```
   *(Best practice: load the key from an environment variable such as `GEMINI_API_KEY` rather than committing it.)*

## Usage

After addressing the notes below, launch the app:

```bash
python app.py
```

1. Open the local Gradio URL shown in the terminal.
2. Upload a PDF file using **Upload PDF** and click **Index PDF**.
3. Wait for the **Status** box to confirm how many chunks were indexed.
4. Type a question in **Ask a Question** and click **Ask** to get a context-grounded response.

## Notes Before Running

`app.py` currently includes a few notebook/draft typos to check before running standalone:

- Line 1 has `!pip install -q ...`, which is notebook magic syntax rather than standard Python.
- `genai.configure("YOUR_API_KEY_HERE")` should pass `api_key=...`.
- `upload_pdf` calls `chunk_text(text)`, which is not yet defined in `app.py`.
- In `ask(quetsion)`, the parameter name (`quetsion`), variable (`question`), embedder (`embedding` instead of `embedder`), and method (`llm.generate_text(prompt)` instead of `llm.generate_content(prompt)`) need minor fixes.
- No `requirements.txt` file is included in the repository; install dependencies directly with `pip`.

## License

See the [LICENSE](LICENSE) file for details.
