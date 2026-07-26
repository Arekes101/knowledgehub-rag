# KnowledgeHub AI

Enterprise Retrieval-Augmented Generation (RAG) system for intelligent document Q&A.

## Overview

KnowledgeHub AI is a full-stack RAG application that allows users to upload PDF documents and ask natural language questions about their content. It uses hybrid retrieval (semantic + BM25) to find relevant context and generates answers using Google's Gemini LLM.

## Tech Stack

- **Backend:** FastAPI (Python)
- **LLM:** Google Gemini 2.0 Flash Lite
- **Embeddings:** BAAI/bge-small-en-v1.5 (384-dim)
- **Vector Store:** FAISS (CPU)
- **Hybrid Retrieval:** Semantic search + BM25 keyword search
- **Frontend:** HTML, CSS, JavaScript (served via Jinja2 templates)
- **PDF Processing:** PyMuPDF
- **Text Splitting:** LangChain text splitters

## Features

- PDF document upload and processing
- Hybrid retrieval (semantic + BM25 weighted search)
- Conversational memory for multi-turn Q&A
- Document deduplication
- Real-time chat interface
- RESTful API

## Getting Started

### Prerequisites

- Python 3.10+
- Google Gemini API key

### Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/KnowledgeHub-AI.git
cd KnowledgeHub-AI
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\Activate  # Windows
# source .venv/bin/activate  # Linux/Mac
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### Running the Application

```bash
cd backend
uvicorn app.main:app --reload
```

The application will be available at `http://127.0.0.1:8000`.

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/health` | GET | Health check |
| `/upload` | POST | Upload a PDF document |
| `/chat` | POST | Send a query and get an answer |
| `/documents` | GET | List uploaded documents |

## Project Structure

```
KnowledgeHub-AI/
├── backend/
│   ├── app/
│   │   ├── api/          # API route handlers
│   │   ├── core/         # Configuration, logging, vector DB
│   │   ├── models/       # Pydantic models
│   │   ├── schemas/      # Request/response schemas
│   │   ├── services/     # Business logic (RAG, embeddings, LLM, etc.)
│   │   └── main.py       # FastAPI application entry point
│   ├── static/           # CSS, JavaScript
│   ├── templates/        # HTML templates
│   ├── uploads/          # Uploaded PDF files
│   └── vector_store/     # FAISS index storage
├── .env                  # Environment variables
├── .gitignore
└── requirements.txt
```

## Configuration

Key settings in `backend/app/core/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `GEMINI_MODEL` | `gemini-2.0-flash-lite` | Gemini model version |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence transformer model |
| `EMBEDDING_DIMENSION` | `384` | Embedding vector size |
| `DEFAULT_TOP_K` | `5` | Number of chunks to retrieve |
| `SEMANTIC_WEIGHT` | `0.7` | Weight for semantic search |
| `BM25_WEIGHT` | `0.3` | Weight for keyword search |
