from app.services.vector_store import VectorStore

vector_store = None
bm25_service = None


def initialize_vector_store(dimension: int):
    global vector_store

    if vector_store is None:
        vector_store = VectorStore(dimension)

    return vector_store


def load_vector_store(dimension: int):
    """
    Initialize the vector store and load it from disk if available.
    """
    store = initialize_vector_store(dimension)

    if store.load():
        print("✅ Existing vector store loaded.")
    else:
        print("ℹ️ No saved vector store found.")

    return store


def get_vector_store():
    return vector_store


# ---------- BM25 ----------

def set_bm25_service(service):
    global bm25_service
    bm25_service = service


def get_bm25_service():
    return bm25_service