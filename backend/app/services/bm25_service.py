from rank_bm25 import BM25Okapi

from app.core.logger import get_logger
from app.core.vector_db import get_vector_store

logger = get_logger(__name__)


class BM25Service:

    def __init__(self):
        self.documents = []
        self.bm25 = None

    def build_index(self):

        store = get_vector_store()

        if store is None:
            return

        self.documents = store.documents

        tokenized_docs = [
            doc["text"].lower().split()
            for doc in self.documents
        ]

        if tokenized_docs:
            self.bm25 = BM25Okapi(tokenized_docs)
        else:
            self.bm25 = None

        logger.info(
            f"BM25 indexed {len(self.documents)} chunks."
        )

    def search(self, query: str, top_k: int = 5):

        if self.bm25 is None:
            return []

        scores = self.bm25.get_scores(
            query.lower().split()
        )

        ranked = sorted(
            zip(scores, self.documents),
            key=lambda x: x[0],
            reverse=True
        )

        results = []

        for score, doc in ranked[:top_k]:

            results.append(
                {
                    "document": doc,
                    "score": float(score)
                }
            )

        return results


bm25_service = BM25Service()