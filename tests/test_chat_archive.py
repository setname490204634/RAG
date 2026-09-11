import json

from src.rag.agentic_search.models import Evidence, FinalAnswer
from src.rag.agentic_search.persistence import ChatArchive, ChatPersistence
from src.rag.agentic_search.trace import PipelineTrace


def test_chat_archive_lifecycle_and_monotonic_numbering(tmp_path):
    archive = ChatArchive(tmp_path / "chats")
    first = archive.create("conv_first")
    second = archive.create("conv_second")

    assert [item["chat_id"] for item in archive.list_chats()] == ["chat1", "chat2"]
    assert archive.load_chat(tmp_path / "chats" / "chat1" / "chat.json")["conversation_id"] == "conv_first"

    archive.delete_chat("chat1")
    third = archive.create("conv_third")

    assert first["chat_id"] == "chat1"
    assert second["chat_id"] == "chat2"
    assert third["chat_id"] == "chat3"
    assert [item["chat_id"] for item in archive.list_chats()] == ["chat2", "chat3"]


def test_persistence_mirrors_messages_and_pipeline_snapshot_to_chat_file(tmp_path):
    archive = ChatArchive(tmp_path / "chats")
    store = ChatPersistence(tmp_path / "history.sqlite3", archive=archive)
    conversation_id = store.create_conversation()
    user_id = store.add_message(conversation_id, "user", "Question")
    trace = PipelineTrace.create(conversation_id, user_id, "Question")
    trace.evidence = [Evidence(id="E1", text="Evidence", filename="doc.md")]

    store.persist_pipeline(trace, FinalAnswer("Answer", evidence_ids=["E1"]))
    record = archive.load_chat("chat1")

    assert [item["role"] for item in record["messages"]] == ["user", "assistant"]
    assert record["messages"][-1]["content"] == "Answer"
    assert record["pipeline_runs"][0]["run_id"] == trace.run_id
    assert json.loads((tmp_path / "chats" / "chat1" / "chat.json").read_text(encoding="utf-8"))["chat_id"] == "chat1"