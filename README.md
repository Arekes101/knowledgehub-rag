# KnowledgeHub

[![CI](https://github.com/Arekes101/knowledgehub-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Arekes101/knowledgehub-rag/actions/workflows/ci.yml)

Upload PDFs and ask questions about them. KnowledgeHub finds the passages that matter, has Gemini write an answer from them, and shows which pages it used.

## How it works

1. PyMuPDF reads the text, which is split into overlapping chunks made of whole sentences.
2. Each chunk is embedded with `BAAI/bge-small-en-v1.5` and stored in a FAISS index.
3. Gemini rewrites your message as a standalone question and decides whether it needs the documents.
4. Two searches run: by meaning (FAISS, 70% of the score) and by keyword (BM25, 30%).
5. The five best chunks go to Gemini, which answers from them or says the answer is not there.

**Built with:** Python, FastAPI, FAISS, BM25, FastEmbed, Gemini, plain HTML, CSS and JavaScript

## Search quality

How often the passage with the answer appears in the results, for 40 questions about five short documents:

| Search | Top 1 | Top 3 | Top 5 | MRR |
| --- | --- | --- | --- | --- |
| Keyword only | 45.0% | 70.0% | 75.0% | 0.59 |
| Meaning only | 57.5% | 82.5% | 95.0% | 0.72 |
| **Both (used here)** | **72.5%** | **92.5%** | **95.0%** | **0.83** |

MRR is the average of 1 divided by the position of the right passage. The set is small (16 passages) and was written for this project, so use it to compare the methods, not to predict results on your documents. It measures search only, not the answers Gemini writes. CI fails if the combined search drops below 90% in the top 5.

```bash
python -m evaluation.evaluate --misses
```

## Run it

You need a [Gemini API key](https://aistudio.google.com/apikey). Copy `.env.example` to `.env` and add the key.

With Docker:

```bash
docker build -t knowledgehub .
docker run --env-file .env -p 127.0.0.1:8000:8000 -v knowledgehub:/srv/data knowledgehub
```

With Python 3.12:

```bash
python -m venv .venv
.venv\Scripts\activate          # source .venv/bin/activate on macOS and Linux
pip install -r requirements.txt
uvicorn app.main:app
```

Open http://localhost:8000. Outside Docker, the first start downloads the embedding model (about 70 MB).

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use small stand-ins for the embedding model and Gemini, so they need no key and no download.

## Structure

| File | Purpose |
| --- | --- |
| `app/main.py` | Web application and API |
| `app/chat.py` | Answers a question and remembers the conversation |
| `app/index.py` | Stores chunks and searches them |
| `app/pdf.py` | Reads and splits PDFs |
| `app/llm.py` | Prompts and calls to Gemini |
| `app/config.py` | Settings |
| `evaluation/` | Search quality measurement |

Interactive API documentation is at `/docs` while the app runs.

## Known limitations

- There is no sign-in, so everyone using a running copy shares the same documents. Run it locally or behind your own access control.
- Scanned PDFs without a text layer are not supported.
- Conversations are kept in memory and end when the server restarts.

## License

[MIT](LICENSE)
