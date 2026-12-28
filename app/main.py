"""The web application."""

from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from app import config
from app.chat import ChatService
from app.index import DocumentIndex, DuplicateDocumentError, load_embedder
from app.llm import Gemini, LanguageModel, LanguageModelError
from app.pdf import UnreadablePdfError, read_pdf

STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    session_id: Annotated[str, StringConstraints(max_length=64)] | None = None


def create_app(index: DocumentIndex | None = None, model: LanguageModel | None = None) -> FastAPI:
    """Tests pass in their own index and model. Otherwise the real ones are loaded at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.index = index or DocumentIndex(load_embedder(), config.DATA_DIR)
        app.state.chat = ChatService(app.state.index, model or Gemini())
        yield

    app = FastAPI(title="KnowledgeHub", description="Ask questions about your PDFs", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(LanguageModelError)
    async def model_unavailable(_: Request, error: LanguageModelError):
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.get("/documents")
    def list_documents():
        return app.state.index.documents()

    @app.post("/upload", status_code=201)
    def upload(file: UploadFile):
        filename = PurePosixPath((file.filename or "").replace("\\", "/")).name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(400, "Only PDF files are allowed.")
        content = file.file.read(config.MAX_UPLOAD_BYTES + 1)
        if len(content) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The file is larger than 20 MB.")
        try:
            chunks = read_pdf(filename, content)
            app.state.index.add(chunks)
        except UnreadablePdfError as error:
            raise HTTPException(422, str(error)) from error
        except DuplicateDocumentError as error:
            raise HTTPException(409, str(error)) from error
        return {"filename": filename, "chunks": len(chunks)}

    @app.delete("/documents/{filename}", status_code=204)
    def delete_document(filename: str):
        if not app.state.index.remove(filename):
            raise HTTPException(404, "Document not found.")

    @app.post("/chat")
    def chat(request: ChatRequest):
        return app.state.chat.ask(request.question, request.session_id)

    return app


app = create_app()
