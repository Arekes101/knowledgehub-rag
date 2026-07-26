from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.rag_service import rag_service

router = APIRouter()
from app.core.config import settings

UPLOAD_DIR = Path(settings.UPLOAD_DIR)
UPLOAD_DIR.mkdir(exist_ok=True)

@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    from app.core.registry import get_registry

    registry = get_registry()

    if registry.document_exists(file.filename):
        raise HTTPException(
            status_code=400,
            detail="This document has already been uploaded."
        )

    file_path = UPLOAD_DIR / file.filename

    with open(file_path, "wb") as pdf_file:
        pdf_file.write(await file.read())

    try:
        result = rag_service.upload_document(
            str(file_path),
            file.filename
        )

        return {
            "message": "File uploaded successfully",
            **result
        }

    except Exception as e:

        # Remove the uploaded file if processing failed
        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=f"Upload failed: {str(e)}"
        )