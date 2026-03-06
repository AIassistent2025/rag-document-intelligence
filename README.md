# RAG Document Intelligence

A production-ready Retrieval-Augmented Generation (RAG) system that lets you **ask questions about your PDF documents** and get accurate, sourced answers powered by OpenAI.

Built with LangChain, ChromaDB, and Streamlit — runs fully locally with persistent vector storage.

---

## Features

- **PDF ingestion** — upload any PDF and have it chunked, embedded, and indexed automatically
- **Semantic search** — retrieves the most relevant passages using OpenAI `text-embedding-3-small`
- **Sourced answers** — every response includes the exact page and document source
- **Persistent index** — ChromaDB stores your vector index on disk; no re-indexing needed between runs
- **Two interfaces** — a Streamlit web UI and a full-featured CLI
- **Configurable retrieval** — control how many chunks are retrieved per query (`--k`)

---

## Architecture

```
PDF File
   │
   ▼
PyPDFLoader ──► RecursiveCharacterTextSplitter ──► [Text Chunks]
                                                         │
                                                         ▼
                                              OpenAI Embeddings
                                                         │
                                                         ▼
                                                    ChromaDB
                                                  (local disk)
                                                         │
                    User Question ──────────────────────►│
                                                         ▼
                                               Similarity Search
                                                         │
                                                         ▼
                                        ChatPromptTemplate + gpt-4o-mini
                                                         │
                                                         ▼
                                              Answer + Sources
```

---

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/AIassistent2025/rag-document-intelligence.git
cd rag-document-intelligence
```

**2. Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure your API key**
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

---

## Usage

### Streamlit Web UI

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. Use the sidebar to upload a PDF and index it, then ask questions in the main panel.

### CLI

**Index a PDF:**
```bash
python main.py ingest path/to/report.pdf
```

**Ask a question:**
```bash
python main.py query "What are the key financial risks?"
```

**Retrieve more context (default k=5):**
```bash
python main.py query "Summarize the executive summary" --k 8
```

**Clear the index:**
```bash
python main.py clear
```

---

## Project Structure

```
rag-document-intelligence/
├── src/
│   ├── __init__.py
│   ├── ingestor.py      # PDF loading, chunking, ChromaDB indexing
│   └── qa_chain.py      # RAG chain: retrieval + LLM answer generation
├── tests/
│   ├── __init__.py
│   └── test_core.py     # Unit tests for ingestor and RAG chain
├── data/                # Place your PDF files here
├── app.py               # Streamlit web interface
├── main.py              # CLI entry point
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector Store | ChromaDB (persistent, local) |
| Orchestration | LangChain (LCEL) |
| PDF Parsing | PyPDFLoader |
| Web UI | Streamlit |
| CLI | argparse |

---

## Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key (required) |

---

## License

MIT
