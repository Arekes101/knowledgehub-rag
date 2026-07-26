from dotenv import load_dotenv

from app.services import bm25_service

load_dotenv()

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.upload import router as upload_router
from app.api.chat import router as chat_router
from app.services.bm25_service import bm25_service

from app.api.documents import router as documents_router

# ---------------------------------------------------
# FastAPI App
# ---------------------------------------------------

app = FastAPI(
    title="KnowledgeHub AI",
    description="Enterprise Retrieval-Augmented Generation System",
    version="1.0.0",
)

# ---------------------------------------------------
# Project Paths
# ---------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

# backend/static
STATIC_DIR = BASE_DIR / "static"

# backend/templates
TEMPLATE_DIR = BASE_DIR / "templates"

# ---------------------------------------------------
# Static Files
# ---------------------------------------------------

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)

# ---------------------------------------------------
# Templates
# ---------------------------------------------------

templates = Jinja2Templates(
    directory=str(TEMPLATE_DIR)
)

# ---------------------------------------------------
# Home Page
# ---------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )

# ---------------------------------------------------
# Health Check
# ---------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "version": "1.0.0",
        "service": "KnowledgeHub AI"
    }

# ---------------------------------------------------
# API Routers
# ---------------------------------------------------

from app.core.vector_db import load_vector_store
from app.core.registry import initialize_registry


@app.on_event("startup")
async def startup_event():

    initialize_registry()

    EMBEDDING_DIMENSION = 384

    load_vector_store(EMBEDDING_DIMENSION)

    bm25_service.build_index()

app.include_router(upload_router)
app.include_router(chat_router)
app.include_router(documents_router)