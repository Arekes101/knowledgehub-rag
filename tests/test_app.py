"""Tests for the whole application, with small stand-ins for the embedding model and Gemini."""

import re

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import config
from app.chat import ChatService
from app.index import DocumentIndex
from app.llm import NOT_FOUND, Gemini, LanguageModelError, Message, Plan
from app.main import create_app
from app.pdf import Chunk, split_text


def embed(texts):
    """Counts letters. Similar words get similar vectors, which is enough for these tests."""
    return np.array([[text.lower().count(letter) + 0.01 for letter in "abcdefghijklmnopqrstuvwxyz"] for text in texts])


class FakeModel:
    def __init__(self):
        self.histories = []
        self.passages = []

    def plan(self, message, history):
        self.histories.append(history)
        return Plan(question=message, needs_documents="hello" not in message)

    def answer(self, question, matches):
        self.passages.append([match.chunk.text for match in matches])
        return "From the documents"

    def chat(self, question):
        return "Hi"


def pdf(*pages):
    with pymupdf.open() as document:
        for text in pages:
            document.new_page().insert_text((72, 72), text)
        return document.tobytes()


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def client(tmp_path, model):
    with TestClient(create_app(DocumentIndex(embed, tmp_path), model)) as test_client:
        yield test_client


def upload(client, name="guide.pdf", content=None):
    content = pdf("Boil the kettle first.", "Warranty code is ZX-9.") if content is None else content
    return client.post("/upload", files={"file": (name, content, "application/pdf")})


def test_upload_list_and_delete(client):
    assert upload(client).status_code == 201
    assert client.get("/documents").json() == [{"filename": "guide.pdf", "pages": 2, "chunks": 2}]
    assert upload(client).status_code == 409
    assert client.delete("/documents/guide.pdf").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete("/documents/guide.pdf").status_code == 404


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("notes.txt", b"hello", 400),
        ("fake.pdf", b"not a pdf", 422),
        ("empty.pdf", b"", 422),
        ("scanned.pdf", pdf(""), 422),
    ],
)
def test_refuses_files_it_cannot_read(client, name, content, status):
    assert upload(client, name, content).status_code == status
    assert client.get("/documents").json() == []


def test_refuses_large_files(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 10)
    assert upload(client).status_code == 413


def test_folders_in_a_file_name_are_dropped(client, tmp_path):
    for name in ("../../evil.pdf", "..\\..\\evil2.pdf"):
        assert upload(client, name).status_code == 201
    assert [document["filename"] for document in client.get("/documents").json()] == ["evil.pdf", "evil2.pdf"]
    assert not list(tmp_path.parent.glob("evil*"))


def test_answer_uses_the_right_passage_and_names_the_page(client, model):
    upload(client)
    reply = client.post("/chat", json={"question": "What is the warranty code?"}).json()
    assert model.passages[0][0] == "Warranty code is ZX-9."
    assert reply["sources"][0] == {"filename": "guide.pdf", "page": 2}


def test_conversation_is_remembered_per_session(client, model):
    upload(client)
    session = client.post("/chat", json={"question": "What is the code?"}).json()["session_id"]
    client.post("/chat", json={"question": "And the kettle?", "session_id": session})
    client.post("/chat", json={"question": "Unrelated"})
    assert [message.content for message in model.histories[1]] == ["What is the code?", "From the documents"]
    assert model.histories[2] == []


def test_small_talk_and_missing_documents(client, model):
    assert client.post("/chat", json={"question": "hello"}).json()["answer"] == "Hi"
    reply = client.post("/chat", json={"question": "What is the code?"}).json()
    assert (reply["answer"], reply["sources"], model.passages) == (NOT_FOUND, [], [])
    assert client.post("/chat", json={"question": "   "}).status_code == 422


def test_old_conversations_are_forgotten(monkeypatch, model):
    monkeypatch.setattr(config, "MAX_SESSIONS", 2)
    chat = ChatService(DocumentIndex(embed), model)
    for session in ("a", "b", "c", "a"):
        chat.ask("hello", session)
    assert model.histories[-1] == []
    for _ in range(20):
        chat.ask("hello", "a")
    assert len(model.histories[-1]) == config.MAX_HISTORY_MESSAGES


def test_a_missing_key_gives_a_clear_error(tmp_path):
    with TestClient(create_app(DocumentIndex(embed, tmp_path), Gemini(api_key=""))) as client:
        reply = client.post("/chat", json={"question": "Anything?"})
    assert reply.status_code == 503
    assert "GEMINI_API_KEY" in reply.json()["detail"]


def test_index_survives_a_restart(tmp_path):
    first = DocumentIndex(embed, tmp_path)
    first.add([Chunk("a.pdf", 1, "Kettles boil water"), Chunk("a.pdf", 2, "Zebras graze")])
    first.add([Chunk("b.pdf", 1, "Maps show roads")])
    first.remove("a.pdf")
    second = DocumentIndex(embed, tmp_path)
    assert second.documents() == first.documents() == [{"filename": "b.pdf", "pages": 1, "chunks": 1}]
    assert second.search("roads") == first.search("roads")
    second.remove("b.pdf")
    assert DocumentIndex(embed, tmp_path).search("roads") == []


@pytest.mark.parametrize("mode", ["hybrid", "semantic", "keyword"])
def test_every_search_mode_finds_an_exact_word(mode):
    index = DocumentIndex(embed)
    index.add([Chunk("a.pdf", 1, text) for text in ("quizzical jazz", "plain bread", "open window")])
    assert index.search("quizzical jazz", k=1, mode=mode)[0].chunk.text == "quizzical jazz"


def test_split_text_keeps_every_sentence_and_the_size_limit():
    sentences = [f"Sentence number {i} has some words in it." for i in range(60)] + ["x" * 1300 + "."]
    chunks = split_text(" \n ".join(sentences), size=300, overlap=80)
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert all(any(sentence in chunk for chunk in chunks) for sentence in sentences[:-1])
    assert any(chunks[i].split(". ")[-1] in chunks[i + 1] for i in range(3))
    assert sum(len(re.sub("[^x]", "", chunk)) for chunk in chunks) >= 1300
    assert split_text("  \n ") == []


class FakeClient:
    """Stands in for the Gemini client."""

    def __init__(self, reply):
        self.reply = reply
        self.models = self

    def generate_content(self, **request):
        self.request = request
        if isinstance(self.reply, Exception):
            raise self.reply
        return type("Response", (), {"text": self.reply})


def test_gemini_plans_and_falls_back_when_the_reply_is_not_json():
    good = Gemini(client=FakeClient('{"question": "Hi?", "needs_documents": false}'))
    assert good.plan("hi", [Message(role="user", content="x")]) == Plan(question="Hi?", needs_documents=False)
    assert Gemini(client=FakeClient("sorry")).plan("hi", []) == Plan(question="hi", needs_documents=True)


def test_gemini_errors_do_not_leak_details():
    for reply in (RuntimeError("secret-key-123"), ""):
        with pytest.raises(LanguageModelError) as caught:
            Gemini(client=FakeClient(reply)).chat("hi")
        assert "secret" not in str(caught.value)
