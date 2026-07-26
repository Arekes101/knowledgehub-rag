from dotenv import load_dotenv
import os

load_dotenv()
class Settings:

    GEMINI_MODEL = "gemini-3.1-flash-lite"

    EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

    EMBEDDING_DIMENSION = 384

    DEFAULT_TOP_K = 5

    SIMILARITY_THRESHOLD = 1.2

    VECTOR_STORE_DIR = "vector_store"

    UPLOAD_DIR = "uploads"

    # Hybrid Retrieval
    SEMANTIC_WEIGHT = 0.7
    BM25_WEIGHT = 0.3
    HYBRID_TOP_K = 5


settings = Settings()