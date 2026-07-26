from pathlib import Path
import pickle

import faiss
import numpy as np

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)


class VectorStore:

    def __init__(self, dimension: int):

        self.index = faiss.IndexFlatL2(dimension)

        self.documents = []

        self.store_dir = Path(settings.VECTOR_STORE_DIR)
        self.store_dir.mkdir(exist_ok=True)

        self.index_path = self.store_dir / "faiss.index"
        self.chunk_path = self.store_dir / "chunks.pkl"

    # ----------------------------
    # Add vectors
    # ----------------------------

    def add(self, embeddings, chunks):

        vectors = np.array(embeddings).astype("float32")

        self.index.add(vectors)

        self.documents.extend(chunks)

        logger.info(f"Total vectors in FAISS: {self.index.ntotal}")

    # ----------------------------
    # Search
    # ----------------------------

    def search(self, query_embedding, k=3):

        query = np.array([query_embedding]).astype("float32")

        distances, indices = self.index.search(query, k)

        results = []

        for distance, idx in zip(distances[0], indices[0]):

            if idx < len(self.documents):

                results.append({
                    "document": self.documents[idx],
                    "distance": float(distance)
                })

        return results

    # ----------------------------
    # Save
    # ----------------------------

    def save(self):

        faiss.write_index(
            self.index,
            str(self.index_path)
        )

        with open(self.chunk_path, "wb") as f:
            pickle.dump(self.documents, f)

        logger.info("Vector store saved.")

    # ----------------------------
    # Load
    # ----------------------------

    def load(self):

        if not self.index_path.exists():
            logger.warning("No saved vector store found.")
            return False

        self.index = faiss.read_index(
            str(self.index_path)
        )

        with open(self.chunk_path, "rb") as f:
            self.documents = pickle.load(f)

        logger.info("Vector store loaded.")

        return True

    # ----------------------------
    # Clear
    # ----------------------------

    def clear(self):

        dimension = self.index.d

        self.index = faiss.IndexFlatL2(dimension)

        self.documents = []

        logger.info("Vector store cleared.")