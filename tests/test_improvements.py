from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from rag.agentic_search import ChatArchive
from rag.agentic_search.models import ChatMessage, Evidence, FinalAnswer, SearchQuery
from rag.agentic_search.search import AgenticSearchRunner, fit_evidence
from rag.agentic_search.serialization import parse_json_text
from rag.api import create_app
from rag.utils.dataclasses import Chunk
from rag.utils.language import detect_language, language_from_filename


# --- ingest: duplicate indexing bug -------------------------------------------------------

class MemoryStore:
    """Minimal in-memory store that mimics the Qdrant payload semantics."""

    def __init__(self):
        self.points = []

    def has_document(self, doc_hash):
        return any(chunk.doc_hash == doc_hash for chunk in self.points)

    def delete_source(self, source_path, filename=None):
        self.points = [
            chunk for chunk in self.points
            if chunk.source_path != source_path and not (chunk.source_path is None and chunk.file == filename)
        ]

    def upsert(self, chunks, vectors):
        self.points.extend(chunks)


class OneChunkParser:
    def parseDocument(self, path):
        return Path(path).read_text(encoding="utf-8")


class TextChunker:
    def chunk_doc(self, dl_doc, document):
        return [Chunk(uuid4(), document.id, dl_doc, document.filename, None, None, None, "chunk-text-hash")]


class CountingEmbedder:
    def __init__(self):
        self.batches = []

    def embed_document(self, text):
        raise AssertionError("batched embedding should be used")

    def embed_documents(self, texts):
        self.batches.append(list(texts))
        return [[0.0] for _ in texts]


def make_pipeline(tmp_path, store):
    from rag.ingest.ingestPipeline import IngestPipeline

    return IngestPipeline(OneChunkParser(), TextChunker(), CountingEmbedder(), store, documents_dir=tmp_path)


def test_reloading_an_unchanged_file_is_skipped(tmp_path):
    path = tmp_path / "law-cz" / "zakon.cs.md"
    path.parent.mkdir()
    path.write_text("Obsah zákona", encoding="utf-8")
    store = MemoryStore()
    pipeline = make_pipeline(tmp_path, store)

    first = pipeline.ingest_file(str(path))
    second = pipeline.ingest_file(str(path))

    assert first["status"] == "indexed"
    assert second["status"] == "skipped"
    assert len(store.points) == 1
    chunk = store.points[0]
    assert chunk.doc_set == "law-cz"
    assert chunk.lang == "cs"
    assert chunk.chunk_index == 0
    assert chunk.hash == "chunk-text-hash"  # chunk hash is kept, file hash lives in doc_hash
    assert chunk.doc_hash == first["hash"]


def test_changed_file_replaces_previous_version_and_legacy_chunks(tmp_path):
    path = tmp_path / "notes.en.md"
    path.write_text("old", encoding="utf-8")
    store = MemoryStore()
    # Legacy chunk from the old pipeline: no source_path, same file name.
    store.points.append(Chunk(uuid4(), uuid4(), "legacy", "notes.en.md", None, None, None, "h"))
    pipeline = make_pipeline(tmp_path, store)

    pipeline.ingest_file(str(path))
    path.write_text("new", encoding="utf-8")
    pipeline.ingest_file(str(path))

    assert [chunk.text for chunk in store.points] == ["new"]
    assert store.points[0].doc_set == "default"

    pipeline.remove_file(path)
    assert store.points == []


def test_identical_content_in_another_file_is_indexed_once_and_its_old_chunks_removed(tmp_path):
    class PathAwareStore(MemoryStore):
        def has_source(self, doc_hash, source_path):
            return any(c.doc_hash == doc_hash and c.source_path == source_path for c in self.points)

    first = tmp_path / "a-faq.md"
    second = tmp_path / "b-faq.md"
    first.write_text("same placeholder", encoding="utf-8")
    second.write_text("same placeholder", encoding="utf-8")
    store = PathAwareStore()
    store.points.append(Chunk(uuid4(), uuid4(), "legacy", "b-faq.md", None, None, None, "h"))
    pipeline = make_pipeline(tmp_path, store)

    assert pipeline.ingest_file(str(first))["status"] == "indexed"
    result = pipeline.ingest_file(str(second))

    assert result["reason"] == "duplicate_content"
    assert [chunk.file for chunk in store.points] == ["a-faq.md"]
    assert pipeline.ingest_file(str(first))["reason"] == "already_indexed"


# --- search: per-file cap and duplicate removal --------------------------------------------

def test_search_caps_chunks_per_file_and_drops_duplicate_texts():
    from rag.search.search import SearchPipeline

    hits = [
        {"id": 1, "score": 0.9, "payload": {"text": "a1", "file": "a.md"}},
        {"id": 2, "score": 0.8, "payload": {"text": "a1", "file": "a-copy.md"}},
        {"id": 3, "score": 0.7, "payload": {"text": "a2", "file": "a.md"}},
        {"id": 4, "score": 0.6, "payload": {"text": "a3", "file": "a.md"}},
        {"id": 5, "score": 0.5, "payload": {"text": "b1", "file": "b.md"}},
    ]

    class Store:
        def search(self, vector, limit):
            return hits

    class Embedder:
        def embed_query(self, query):
            return [0.0]

    class Reranker:
        def rerank(self, query, chunks):
            return chunks

    pipeline = SearchPipeline(Embedder(), Store(), Reranker(), search_limit=5, max_chunks_per_file=2)

    assert [item["id"] for item in pipeline.search("q", limit=3)] == [1, 3, 5]
    # When the cap leaves too few results, skipped chunks fill the gap (in rank order).
    assert [item["id"] for item in pipeline.search("q", limit=4)] == [1, 3, 4, 5]


# --- agentic runner: limits and language preference ----------------------------------------

def test_runner_clamps_limit_and_falls_back_when_language_has_no_results():
    calls = []

    class Pipeline:
        search_limit = 3

        def search(self, query, limit, filters=None):
            calls.append((limit, filters))
            if filters and filters.get("language") == "cs":
                return []
            return [{"text": "english text", "metadata": {"file": "x.en.md"}}]

    runner = AgenticSearchRunner(search_pipeline=Pipeline())
    runner.preferred_language = "cs"
    evidence = runner.run([SearchQuery(query="dotaz")])

    assert [item.text for item in evidence] == ["english text"]
    assert calls == [(3, {"language": "cs"}), (3, None)]


def test_fit_evidence_respects_budget_but_keeps_one_item():
    items = [Evidence(id=f"E{i}", text="x" * 1000) for i in range(5)]
    assert len(fit_evidence(items, 2500)) == 2
    assert len(fit_evidence(items, 10)) == 1
    assert len(fit_evidence(items, 0)) == 5


# --- router: uses the latest messages ------------------------------------------------------

def test_router_sends_last_ten_messages(monkeypatch):
    import rag.agentic_search.router as router_module

    captured = {}

    def fake_call(prompt, **kwargs):
        captured["prompt"] = prompt
        captured["role"] = kwargs.get("role")
        return {"use_rag": False, "confidence": 1.0}

    monkeypatch.setattr(router_module, "call_llm_json", fake_call)
    history = [ChatMessage(role="user", content=f"message-{index:02d}") for index in range(15)]
    router_module.Router().decide("next?", history)

    assert "message-14" in captured["prompt"]
    assert "message-05" in captured["prompt"]
    assert "message-04" not in captured["prompt"]
    assert captured["role"] == "router"


# --- JSON parsing and language helpers ------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ('<think>reasoning {"no": 1}</think>\n{"a": 1}', {"a": 1}),
    ('```json\n{"a": 2}\n```', {"a": 2}),
    ('Sure! {"answer": "line1\nline2"} Hope it helps.', {"answer": "line1\nline2"}),
    ('{"answer": "has ```code``` inside"}', {"answer": "has ```code``` inside"}),
])
def test_parse_json_text_is_robust(raw, expected):
    assert parse_json_text(raw) == expected


def test_language_helpers():
    assert language_from_filename("analyza-rizik.cs.md") == "cs"
    assert language_from_filename("audit.en.md") == "en"
    assert language_from_filename("Smlouva.tpl") is None
    assert detect_language("co jsou nejlepsi rewardy pro uceni?") == "cs"
    assert detect_language("Jak se provádí analýza rizik?") == "cs"
    assert detect_language("What are the best rewards for learning?") == "en"
    assert detect_language("BIA") is None


# --- API: server-sent events ---------------------------------------------------------------

class StreamingFakeChat:
    received: dict = {}

    def __init__(self, persistence, conversation_id):
        self.persistence = persistence
        self.conversation_id = conversation_id

    def ask(self, question, conversation, useRAG, verifyRAG, **options):
        self.__class__.received = options
        on_event = options.get("on_event")
        self.persistence.add_message(self.conversation_id, "user", question)
        on_event({"stage": "retrieving", "detail": "Searching documents"})
        on_event({"stage": "answer_generating", "detail": "Writing the answer"})
        answer = FinalAnswer(answer="Streamed response", sources=["doc.md"])
        self.persistence.add_message(self.conversation_id, "assistant", answer.answer)
        return answer


def test_stream_endpoint_emits_stages_then_message(tmp_path: Path):
    client = TestClient(create_app(archive=ChatArchive(tmp_path / "chats"), chat_factory=StreamingFakeChat))
    conversation_id = client.post("/api/conversations").json()["id"]

    response = client.post(
        f"/api/conversations/{conversation_id}/messages/stream",
        json={"content": "hello", "rag_mode": "on", "verification_mode": "off", "language": "cs", "doc_set": "law-cz"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [block.split("\n")[0].removeprefix("event: ") for block in response.text.strip().split("\n\n")]
    assert events == ["stage", "stage", "stage", "message"]
    assert '"Streamed response"' in response.text
    assert StreamingFakeChat.received["language"] == "cs"
    assert StreamingFakeChat.received["doc_set"] == "law-cz"
