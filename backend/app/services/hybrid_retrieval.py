from app.core.config import settings
from app.core.logger import get_logger

from app.services.retrieval_service import retrieval_service
from app.services.bm25_service import bm25_service

logger = get_logger(__name__)


class HybridRetrievalService:

    def retrieve(self, query: str):

        semantic_results = retrieval_service.retrieve(query)

        keyword_results = bm25_service.search(query)

        merged = {}

        # ---------- Semantic ----------
        for rank, result in enumerate(semantic_results):

            doc = result["document"]

            key = (
                doc["filename"],
                doc["page"],
                doc["text"]
            )

            semantic_score = 1 / (1 + result["distance"])

            merged[key] = {
                "document": doc,
                "semantic": semantic_score,
                "bm25": 0
            }

        # ---------- BM25 ----------
        if keyword_results:

            max_score = max(
                r["score"]
                for r in keyword_results
            )

            if max_score == 0:
                max_score = 1

            for result in keyword_results:

                doc = result["document"]

                key = (
                    doc["filename"],
                    doc["page"],
                    doc["text"]
                )

                bm25_score = result["score"] / max_score

                if key not in merged:

                    merged[key] = {
                        "document": doc,
                        "semantic": 0,
                        "bm25": bm25_score
                    }

                else:

                    merged[key]["bm25"] = bm25_score

        results = []

        for item in merged.values():

            hybrid_score = (
                settings.SEMANTIC_WEIGHT * item["semantic"]
                +
                settings.BM25_WEIGHT * item["bm25"]
            )

            results.append({
                "document": item["document"],
                "distance": 1 - hybrid_score,
                "hybrid_score": hybrid_score
            })

        results.sort(
            key=lambda x: x["hybrid_score"],
            reverse=True
        )

        logger.info(
            f"Hybrid retrieval returned {len(results)} chunks."
        )

        return results[:settings.HYBRID_TOP_K]


hybrid_retrieval = HybridRetrievalService()