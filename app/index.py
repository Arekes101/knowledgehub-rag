"""Stores chunks and finds the ones that match a question, by meaning (FAISS) and by keyword (BM25)."""

import json
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
from rank_bm25 import BM25Plus

from app import config
from app.pdf import Chunk

Embed = Callable[[list[str]], np.ndarray]
Mode = Literal["hybrid", "semantic", "keyword"]


@dataclass(frozen=True)
class Match:
    chunk: Chunk
    score: float


class DuplicateDocumentError(ValueError):
    """A document with this name is already in the index."""


def load_embedder() -> Embed:
    """Loads the embedding model. The first call downloads it (about 70 MB)."""
    from fastembed import TextEmbedding

    model = TextEmbedding(config.EMBEDDING_MODEL)
    return lambda texts: np.array(list(model.embed(texts)))


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _scale(scores: np.ndarray) -> np.ndarray:
    """Stretches scores to the range 0 to 1, so that both searches can be added together."""
    spread = scores.max() - scores.min()
    return (scores - scores.min()) / spread if spread > 0 else np.zeros_like(scores)


class DocumentIndex:
    def __init__(self, embed: Embed, directory: Path | None = None):
        self._embed = embed
        self._directory = directory
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._vectors = np.empty((0, 0), dtype="float32")
        if directory and (directory / "chunks.json").exists():
            saved = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
            self._replace([Chunk(**chunk) for chunk in saved], np.load(directory / "vectors.npy"))

    def add(self, chunks: list[Chunk]) -> None:
        vectors = self._embed([chunk.text for chunk in chunks]).astype("float32")
        faiss.normalize_L2(vectors)
        with self._lock:
            if any(document["filename"] == chunks[0].filename for document in self.documents()):
                raise DuplicateDocumentError("A document with this name is already uploaded.")
            combined = np.vstack([self._vectors, vectors]) if self._chunks else vectors
            self._replace([*self._chunks, *chunks], combined)
            self._save()

    def remove(self, filename: str) -> bool:
        with self._lock:
            keep = [i for i, chunk in enumerate(self._chunks) if chunk.filename != filename]
            if len(keep) == len(self._chunks):
                return False
            self._replace([self._chunks[i] for i in keep], self._vectors[keep])
            self._save()
            return True

    def documents(self) -> list[dict]:
        with self._lock:
            found: dict[str, dict] = {}
            for chunk in self._chunks:
                entry = found.setdefault(chunk.filename, {"filename": chunk.filename, "pages": 0, "chunks": 0})
                entry["pages"] = max(entry["pages"], chunk.page)
                entry["chunks"] += 1
            return list(found.values())

    def search(self, question: str, k: int = config.TOP_K, mode: Mode = "hybrid") -> list[Match]:
        query = self._embed([question]).astype("float32")
        faiss.normalize_L2(query)
        with self._lock:
            if not self._chunks:
                return []
            semantic = np.zeros(len(self._chunks))
            amount = min(max(k, config.CANDIDATES), len(self._chunks))
            similarities, positions = self._faiss.search(query, amount)
            semantic[positions[0]] = _scale(similarities[0]) if mode == "hybrid" else similarities[0]
            keyword = _scale(np.array(self._bm25.get_scores(tokenize(question))))

            scores = {
                "semantic": semantic,
                "keyword": keyword,
                "hybrid": config.SEMANTIC_WEIGHT * semantic + config.KEYWORD_WEIGHT * keyword,
            }[mode]
            best = np.argsort(-scores, kind="stable")[:k]
            return [Match(self._chunks[i], round(float(scores[i]), 4)) for i in best if scores[i] > 0]

    def _replace(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self._chunks = chunks
        self._vectors = vectors
        if chunks:
            self._faiss = faiss.IndexFlatIP(vectors.shape[1])
            self._faiss.add(vectors)
            self._bm25 = BM25Plus([tokenize(chunk.text) for chunk in chunks])

    def _save(self) -> None:
        """Writes to temporary files first, so a crash cannot leave a half-written index."""
        if not self._directory:
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        vectors, chunks = self._directory / "vectors.tmp.npy", self._directory / "chunks.tmp"
        np.save(vectors, self._vectors)
        chunks.write_text(json.dumps([asdict(chunk) for chunk in self._chunks]), encoding="utf-8")
        vectors.replace(self._directory / "vectors.npy")
        chunks.replace(self._directory / "chunks.json")
