"""Answers a question: plan it, find passages, write the answer, remember the conversation."""

import threading
from collections import OrderedDict
from uuid import uuid4

from app import config
from app.index import DocumentIndex
from app.llm import NOT_FOUND, LanguageModel, Message


class ChatService:
    def __init__(self, index: DocumentIndex, model: LanguageModel):
        self._index = index
        self._model = model
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, list[Message]] = OrderedDict()

    def ask(self, message: str, session_id: str | None = None) -> dict:
        session_id = session_id or str(uuid4())
        with self._lock:
            history = list(self._sessions.get(session_id, []))

        plan = self._model.plan(message, history)
        matches = self._index.search(plan.question) if plan.needs_documents else []
        if matches:
            answer = self._model.answer(plan.question, matches)
        elif plan.needs_documents:
            answer = NOT_FOUND
        else:
            answer = self._model.chat(plan.question)

        self._remember(session_id, message, answer)
        sources = [] if answer == NOT_FOUND else self._sources(matches)
        return {
            "session_id": session_id,
            "answer": answer,
            "searched_for": plan.question if plan.needs_documents else None,
            "sources": sources,
        }

    def _remember(self, session_id: str, message: str, answer: str) -> None:
        """Keeps the latest messages of the most recently used conversations."""
        with self._lock:
            history = self._sessions.setdefault(session_id, [])
            history += [Message(role="user", content=message), Message(role="assistant", content=answer)]
            del history[: -config.MAX_HISTORY_MESSAGES]
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > config.MAX_SESSIONS:
                self._sessions.popitem(last=False)

    @staticmethod
    def _sources(matches) -> list[dict]:
        pages = dict.fromkeys((match.chunk.filename, match.chunk.page) for match in matches)
        return [{"filename": filename, "page": page} for filename, page in pages]
