from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest
from app.services.rag_service import rag_service

router = APIRouter()


@router.post("/chat")
def chat(request: ChatRequest):
    """
    Chat with the uploaded documents using the RAG pipeline.
    """

    try:
        return rag_service.chat(
            request.question,
            request.session_id
        )
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )