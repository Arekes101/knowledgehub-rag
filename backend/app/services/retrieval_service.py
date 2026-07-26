from app.core.config import settings
from app.core.logger import get_logger
from app.core.vector_db import get_vector_store

from app.services.embedding_service import generate_query_embedding

logger = get_logger(__name__)


class RetrievalService:

    def retrieve(self, query: str, k: int = settings.DEFAULT_TOP_K):
        """
        Retrieve the most relevant document chunks.
        """

        # Generate query embedding
        query_embedding = generate_query_embedding(query)

        # Get vector store
        store = get_vector_store()

        if store is None:
            raise RuntimeError("Vector store is not initialized.")

        # Search FAISS
        results = store.search(query_embedding, k)

        # Filter by similarity threshold
        filtered_results = [
            result
            for result in results
            if result["distance"] <= settings.SIMILARITY_THRESHOLD
        ]

        logger.info(
            f"Retrieved {len(filtered_results)} relevant chunks "
            f"out of {len(results)}."
        )

        return filtered_results


retrieval_service = RetrievalService()