from fastapi import APIRouter

from app.core.registry import get_registry
from app.services.rag_service import rag_service

router = APIRouter()


@router.get("/documents")
def list_documents():
    """
    Return all uploaded documents.
    """

    registry = get_registry()

    return registry.list_documents()

@router.delete("/documents/{filename}")
def delete_document(filename: str):

    return rag_service.delete_document(filename)