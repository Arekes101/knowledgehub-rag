# KnowledgeHub

Upload PDFs and ask questions about them. KnowledgeHub finds the most relevant passages, then has Gemini write an answer from them.

## How it works

1. PyMuPDF extracts the text, and it is split into overlapping chunks.
2. Each chunk is embedded with `BAAI/bge-small-en-v1.5` and stored in a FAISS index.
3. For each question, a router decides whether the documents are needed or a general answer will do.
4. Two searches run: by meaning (FAISS, 70% of the score) and by keyword (BM25, 30%).
5. The five best chunks and the recent conversation go to Gemini, which writes the answer.

**Built with:** Python, FastAPI, FAISS, BM25, Sentence Transformers, Gemini, plain HTML, CSS and JavaScript

## Run it

You need Python 3.12 and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Arekes101/knowledgehub-rag.git
cd knowledgehub-rag
python -m venv .venv
.venv\Scripts\activate          # source .venv/bin/activate on macOS and Linux
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_key
```

Start the server from the `backend` folder:

```bash
cd backend
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. The embedding model is downloaded on first use.

## API

| Method | Path | Action |
| --- | --- | --- |
| POST | `/upload` | Upload a PDF |
| GET | `/documents` | List documents |
| DELETE | `/documents/{filename}` | Delete a document |
| POST | `/chat` | Ask a question |
| GET | `/health` | Health check |

## Settings

Model names, search weights and the number of chunks are in `backend/app/core/config.py`.

## Limitations

There is no sign-in, so everyone using a running copy shares the same documents. Run it locally or behind your own access control. Scanned PDFs without a text layer are not supported.
