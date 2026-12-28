"""Turns a PDF into small overlapping pieces of text."""

import re
from dataclasses import dataclass

import pymupdf

from app import config


class UnreadablePdfError(ValueError):
    """The file is not a PDF, is locked, or has no text."""


@dataclass(frozen=True)
class Chunk:
    filename: str
    page: int
    text: str


def read_pdf(filename: str, content: bytes) -> list[Chunk]:
    try:
        with pymupdf.open(stream=content, filetype="pdf") as document:
            if document.needs_pass:
                raise UnreadablePdfError("This PDF is protected by a password.")
            pages = [page.get_text() for page in document]
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
        raise UnreadablePdfError("This file is not a readable PDF.") from error

    chunks = [Chunk(filename, number, text) for number, page in enumerate(pages, 1) for text in split_text(page)]
    if not chunks:
        raise UnreadablePdfError("No text found. Scanned PDFs are not supported.")
    return chunks


def split_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Packs whole sentences into chunks. Each chunk repeats up to `overlap` characters of the one before it."""
    text = re.sub(r"\s+", " ", text).strip()
    sentences = [
        part[start : start + size]
        for part in re.split(r"(?<=[.!?])\s+", text)
        for start in range(0, len(part), size)
    ]
    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence])) > size:
            chunks.append(" ".join(current))
            while current and (len(" ".join(current)) > overlap or len(" ".join([*current, sentence])) > size):
                current.pop(0)
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks
