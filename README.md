# Multi-Agent Document Q&A System

Upload PDF documents and ask questions about them in plain English. A router agent automatically decides whether to answer from your documents or fall back to a live web search — so you always get an answer, not just "that's not in the documents."

## What this project does

1. You upload one or more PDFs
2. The system reads, chunks, and indexes them into a vector database
3. You ask a question
4. A router agent looks at your question and decides:
   - **Is this about the uploaded documents?** → answer from the documents, with page-level citations
   - **Is this general knowledge or something the documents don't cover?** → search the web and answer from that instead
5. You get a clear answer, with sources shown when available

## How it works (the big picture)

- **Streamlit** (`main.py`) — the chat interface, document upload, and a toggle to switch between "documents only" mode and "multi-agent" mode
- **FastAPI** (`app.py`) — the backend server with endpoints for uploading documents, listing/deleting them, and chatting
- **`rag.py`** — handles everything document-related: reading PDFs, splitting them into chunks, storing them in a vector database (Chroma), and retrieving the most relevant chunks to answer a question
- **`multi_agent.py`** — the LangGraph agent that routes each question to the right place: the document search (RAG), or a live web search, depending on what's needed
- **`langgraph_demo.py`** — a small practice exercise (not part of the main app) exploring how LangGraph routing works, using a "teacher / comedian / philosopher" persona picker

## Key features

- **Automatic routing** — no need to tell the system whether to search your documents or the web; it figures that out for you
- **Source citations** — every document-based answer tells you exactly which file and page it came from
- **Smart caching** — if you ask a question you (or someone else) already asked in a similar way, it reuses the previous answer instead of calling the AI again
- **Conversation memory** — follow-up questions can reference what was just discussed
- **Safe fallback** — if the AI's structured response fails for any reason, the system automatically retries and falls back gracefully instead of crashing

## Before you start: things you need installed

- Python 3.10+
- A free Groq API key (for the AI): https://console.groq.com

## Setup (do this once)

### 1. Install Python packages
```bash
pip install -r requirements.txt --break-system-packages
```
*(If there's no `requirements.txt` yet, install the packages imported at the top of `app.py`, `rag.py`, and `multi_agent.py` — fastapi, streamlit, langchain, langgraph, langchain-groq, langchain-huggingface, langchain-community, chromadb, duckduckgo-search, pymupdf, python-dotenv, loguru, numpy, pydantic.)*

### 2. Set up your environment variables
Copy the example file and fill in your real key:
```bash
cp .env.example .env
```
Then open `.env` and add your actual Groq API key.

**Never share your `.env` file or commit it to GitHub — it has your real API key in it.**

## Running the app

You need **2 things running at the same time**, each in its own terminal tab.

### Terminal 1 — start the backend
```bash
uvicorn app:app --reload --port 8000
```

### Terminal 2 — start the chat interface
```bash
streamlit run main.py
```
This should automatically open your browser to `http://localhost:8501`.

## Using the app

1. Upload a PDF using the sidebar
2. Toggle **Multi-agent mode** on if you want the system to fall back to web search for questions your documents don't cover — leave it off if you only want strictly document-grounded answers
3. Ask your question
4. Check the "Sources" section under each answer to see exactly where the information came from

## Project files

| File | What it does |
|---|---|
| `main.py` | The Streamlit chat interface |
| `app.py` | The FastAPI backend and its API endpoints |
| `multi_agent.py` | The LangGraph router that decides between document search and web search |
| `rag.py` | Reads, indexes, and retrieves from uploaded PDFs; handles caching and conversation history |
| `langgraph_demo.py` | A small standalone practice script exploring LangGraph routing (not part of the main app) |

## Notes

- Uploaded PDFs and their vector index are stored locally and are not included in this repository
- The system will only answer document questions using what's actually in your uploaded PDFs — it won't guess or make things up if the answer isn't there
