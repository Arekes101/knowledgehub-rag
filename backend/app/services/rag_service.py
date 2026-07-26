from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from app.core.config import settings
from app.core.logger import get_logger
from app.core.registry import get_registry
from app.core.vector_db import initialize_vector_store

from app.services.bm25_service import bm25_service
from app.services.chunk_service import chunk_text
from app.services.embedding_service import generate_embeddings
from app.services.hybrid_retrieval import hybrid_retrieval
from app.services.llm_service import llm_service
from app.services.memory_service import memory_service
from app.services.pdf_service import extract_text
from app.services.prompt_service import prompt_service
from app.services.query_rewriter import query_rewriter
from app.services.router_service import router_service

logger = get_logger(__name__)


class RAGService:

    # --------------------------------------------------
    # Chat
    # --------------------------------------------------

    def chat(self, query: str, session_id: str | None = None):

        if session_id is None:
            session_id = str(uuid4())

        history = memory_service.get_history(session_id)

        rewritten_query = query_rewriter.rewrite(
            history,
            query
        )

        decision = router_service.route(
            history,
            rewritten_query
        )

        # ---------- DOCUMENT QUESTIONS ----------
        if decision == "DOCUMENT":

            results = hybrid_retrieval.retrieve(
                rewritten_query
            )

            prompt = prompt_service.build_prompt(
                rewritten_query,
                results,
                history
            )

            answer = llm_service.generate(prompt)

        # ---------- GENERAL QUESTIONS ----------
        else:

            results = []

            answer = llm_service.generate(
                rewritten_query
            )

        # Save conversation
        memory_service.add_user_message(
            session_id,
            query
        )

        memory_service.add_assistant_message(
            session_id,
            answer
        )

        # Collect sources
        sources = []
        seen = set()

        for result in results:

            document = result["document"]

            source = (
                document["filename"],
                document["page"]
            )

            if source not in seen:

                seen.add(source)

                sources.append({
                    "filename": document["filename"],
                    "page": document["page"],
                    "distance": result.get("distance")
                })

        logger.info("Chat request completed successfully.")

        return {
            "session_id": session_id,
            "question": query,
            "rewritten_question": rewritten_query,
            "router_decision": decision,
            "answer": answer,
            "sources": sources
        }

    # --------------------------------------------------
    # Upload
    # --------------------------------------------------

    def upload_document(self, file_path: str, filename: str):

        pages = extract_text(file_path)

        documents = chunk_text(pages)

        for document in documents:
            document["filename"] = filename

        embeddings = generate_embeddings(documents)

        store = initialize_vector_store(
            settings.EMBEDDING_DIMENSION
        )

        store.add(
            embeddings,
            documents
        )

        store.save()

        # Build BM25 index
        bm25_service.build_index()

        registry = get_registry()

        registry.add_document(
            filename=filename,
            pages=len(pages),
            chunks=len(documents)
        )

        logger.info(f"Uploaded document: {filename}")

        return {
            "filename": filename,
            "pages": len(pages),
            "total_chunks": len(documents),
            "embedding_dimension": len(embeddings[0]),
        }

    # --------------------------------------------------
    # Delete
    # --------------------------------------------------

    def delete_document(self, filename: str):

        uploads_dir = Path(settings.UPLOAD_DIR)

        file_path = uploads_dir / filename

        if not file_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        file_path.unlink()

        registry = get_registry()

        registry.remove_document(filename)

        self.rebuild_index()

        logger.info(f"Deleted document: {filename}")

        return {
            "message": "Document deleted successfully.",
            "filename": filename
        }

    # --------------------------------------------------
    # Rebuild
    # --------------------------------------------------

    def rebuild_index(self):

        uploads_dir = Path(settings.UPLOAD_DIR)

        store = initialize_vector_store(
            settings.EMBEDDING_DIMENSION
        )

        store.clear()

        for pdf_file in uploads_dir.glob("*.pdf"):

            pages = extract_text(str(pdf_file))

            documents = chunk_text(pages)

            for document in documents:
                document["filename"] = pdf_file.name

            embeddings = generate_embeddings(documents)

            store.add(
                embeddings,
                documents
            )

        store.save()

        # Rebuild BM25
        bm25_service.build_index()

        logger.info(
            "FAISS and BM25 indexes rebuilt successfully."
        )


rag_service = RAGService()