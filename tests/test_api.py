from pathlib import Path

from fastapi.testclient import TestClient

from src.rag.agentic_search import ChatArchive
from src.rag.agentic_search.models import FinalAnswer
from src.rag.api import create_app


class FakeChat:
    calls: list[tuple[str, bool | None, bool | None]] = []

    def __init__(self, persistence, conversation_id):
        self.persistence = persistence
        self.conversation_id = conversation_id

    def ask(self, question, conversation, useRAG, verifyRAG, **options):
        self.__class__.calls.append((question, useRAG, verifyRAG))
        self.persistence.add_message(self.conversation_id, "user", question)
        answer = FinalAnswer(answer="Connected response")
        self.persistence.add_message(self.conversation_id, "assistant", answer.answer)
        return answer


def test_chat_api_crud_and_mode_forwarding(tmp_path: Path):
    FakeChat.calls = []
    archive = ChatArchive(tmp_path / "chats")
    client = TestClient(create_app(archive=archive, chat_factory=FakeChat))

    created = client.post("/api/conversations")
    assert created.status_code == 201
    conversation_id = created.json()["id"]

    renamed = client.patch(f"/api/conversations/{conversation_id}", json={"title": "Research"})
    assert renamed.json()["title"] == "Research"
    listed = client.get("/api/conversations")
    assert listed.status_code == 200
    assert listed.json()["conversations"][0]["id"] == conversation_id

    sent = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "hello", "rag_mode": "on", "verification_mode": "off"},
    )
    assert sent.status_code == 200
    assert sent.json()["message"]["content"] == "Connected response"
    assert FakeChat.calls == [("hello", True, False)]

    messages = client.get(f"/api/conversations/{conversation_id}/messages")
    assert [item["role"] for item in messages.json()] == ["user", "assistant"]

    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 204
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 404