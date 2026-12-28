"""Settings. Values that differ between computers come from the environment or a .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K = 5
CANDIDATES = 20
SEMANTIC_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_SESSIONS = 500
MAX_HISTORY_MESSAGES = 12
