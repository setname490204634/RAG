from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.rag.embeddings.base import EmbeddingServiceBase
from src.rag.ingest.base import ChunkerBase, ParserBase
from src.rag.search.base import RerankerBase, SearchBase
from src.rag.utils.dataclasses import Chunk, Document
from src.rag.vectorstore.base import VectorStoreBase


@pytest.mark.parametrize(
    "base_class",
    [
        EmbeddingServiceBase,
        ChunkerBase,
        ParserBase,
        SearchBase,
        RerankerBase,
        VectorStoreBase,
    ],
)
def test_abc_classes_cannot_be_instantiated(base_class):
    with pytest.raises(TypeError):
        base_class()


def test_vector_store_base_implementation_preserves_abstract_contract():
    pytest.importorskip("qdrant_client")
    from src.rag.vectorstore.vecstore import VectorStore

    assert VectorStore.__abstractmethods__ == set()
    with pytest.raises(NotImplementedError):
        VectorStore().has_document("hash")


def test_embedding_service_uses_normalized_model_embeddings(monkeypatch):
    pytest.importorskip("sentence_transformers")
    import src.rag.embeddings.service as embedding_module

    class FakeEmbedding:
        def tolist(self):
            return [0.1, 0.2]

    class FakeModel:
        def __init__(self, name):
            assert name == embedding_module.EmbeddingService.DEFAULT_MODEL_NAME
            self.calls = []

        def encode(self, text, normalize_embeddings):
            self.calls.append((text, normalize_embeddings))
            return FakeEmbedding()

    monkeypatch.setattr(embedding_module, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(embedding_module.EmbeddingService, "_instance", None)
    monkeypatch.setattr(embedding_module.EmbeddingService, "_model", None)

    service = embedding_module.EmbeddingService()

    assert service.embed_document("document") == [0.1, 0.2]
    assert service.embed_query("query") == [0.1, 0.2]
    assert service._model.calls == [("document", True), ("query", True)]
    assert embedding_module.EmbeddingService() is service


def test_reranker_returns_empty_input_unchanged():
    from src.rag.search.reranker import RerankerService

    service = RerankerService.__new__(RerankerService)
    service.model = SimpleNamespace(predict=lambda pairs: pytest.fail("model should not be called"))

    assert service.rerank("query", []) == []


def test_reranker_sorts_scores_and_preserves_chunk_fields():
    from src.rag.search.reranker import RerankerService

    class DummyModel:
        def predict(self, pairs):
            assert pairs == [("query", "low"), ("query", "high")]
            return [0.1, 0.9]

    service = RerankerService.__new__(RerankerService)
    service.model = DummyModel()
    chunks = [{"text": "low", "id": 1}, {"text": "high", "id": 2}]

    results = service.rerank(" query ", chunks)

    assert [item["id"] for item in results] == [2, 1]
    assert results[0]["rerank_score"] == 0.9
    assert results[0]["text"] == "high"
    assert "rerank_score" not in chunks[0]


def test_reranker_trims_query_and_text_to_model_limit():
    from src.rag.search.reranker import RerankerService

    captured = []

    class DummyModel:
        def predict(self, pairs):
            captured.extend(pairs)
            return [0.5]

    service = RerankerService.__new__(RerankerService)
    service.model = DummyModel()
    service.rerank("  " + "q" * 2000 + "  ", [{"text": "  " + "t" * 2000 + "  "}])

    assert len(captured[0][0]) == 1600
    assert len(captured[0][1]) == 1600


def test_search_pipeline_embeds_retrieves_reranks_and_limits_results():
    from src.rag.search.search import DEFAULT_RETRIEVAL_LIMIT as RETRIEVAL_LIMIT, SearchPipeline

    class Embedder:
        def embed_query(self, query):
            assert query == "what?"
            return [1.0, 2.0]

    class Store:
        def search(self, vector, limit):
            assert vector == [1.0, 2.0]
            assert limit == RETRIEVAL_LIMIT
            return [
                {"id": "a", "score": 0.2, "payload": {"text": "first", "file": "a.pdf"}},
                {"id": "b", "score": 0.3, "payload": {"text": "second", "page": 4}},
            ]

    class Reranker:
        def rerank(self, query, chunks):
            assert query == "what?"
            assert chunks[0]["metadata"] == {"file": "a.pdf"}
            return chunks[::-1]

    result = SearchPipeline(Embedder(), Store(), Reranker()).search("what?", limit=1)

    assert len(result) == 1
    assert result[0]["id"] == "b"


@pytest.mark.parametrize("query, limit", [("", 1), ("   ", 1), ("query", 0), ("query", 6)])
def test_search_pipeline_rejects_invalid_arguments(query, limit):
    from src.rag.search.search import SearchPipeline

    pipeline = SearchPipeline(object(), object(), object())

    with pytest.raises(ValueError):
        pipeline.search(query, limit)


def test_chunker_builds_chunk_metadata(monkeypatch):
    pytest.importorskip("docling")
    import src.rag.ingest.chunker as chunker_module

    class FakeHybridChunker:
        def chunk(self, dl_doc):
            return [
                SimpleNamespace(
                    text="text",
                    meta=SimpleNamespace(
                        headings=["Part", "Section"],
                        doc_items=[SimpleNamespace(prov=[SimpleNamespace(page_no=3)])],
                    ),
                )
            ]

    monkeypatch.setattr(chunker_module, "HybridChunker", FakeHybridChunker)
    document = Document(uuid4(), "report.pdf")
    chunks = chunker_module.Chunker().chunk_doc(object(), document)

    assert len(chunks) == 1
    assert chunks[0].document_id == document.id
    assert chunks[0].file == "report.pdf"
    assert chunks[0].page == 3
    assert chunks[0].section == "Part > Section"
    assert chunks[0].heading == "Section"
    assert chunks[0].hash is not None


def test_chunker_returns_none_for_missing_page_provenance(monkeypatch):
    pytest.importorskip("docling")
    import src.rag.ingest.chunker as chunker_module

    class FakeHybridChunker:
        def chunk(self, dl_doc):
            return [SimpleNamespace(text="text", meta=SimpleNamespace())]

    monkeypatch.setattr(chunker_module, "HybridChunker", FakeHybridChunker)
    chunks = chunker_module.Chunker().chunk_doc(object(), Document(uuid4(), "file.txt"))

    assert chunks[0].page is None
    assert chunks[0].section is None
    assert chunks[0].heading is None


def test_parser_validates_paths_without_initializing_converter(tmp_path):
    pytest.importorskip("docling")
    from src.rag.ingest.parser import DocumentParser

    parser = DocumentParser.__new__(DocumentParser)
    parser.parsers = {}

    with pytest.raises(FileNotFoundError):
        parser.parseDocument(tmp_path / "missing.pdf")
    with pytest.raises(ValueError):
        parser.parseDocument(tmp_path)


def test_parser_returns_fallback_when_parser_fails(tmp_path):
    pytest.importorskip("docling")
    from src.rag.ingest.parser import DocumentParser

    path = tmp_path / "notes.txt"
    path.write_text("content", encoding="utf-8")
    parser = DocumentParser.__new__(DocumentParser)
    parser.parsers = {".txt": lambda value: (_ for _ in ()).throw(RuntimeError("bad file"))}

    result = parser.parseDocument(path)

    assert result["path"] == str(path)
    assert result["content"] is None
    assert "bad file" in result["error"]


def test_ingest_pipeline_indexes_new_file(tmp_path):
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("qdrant_client")
    from src.rag.ingest.ingestPipeline import IngestPipeline

    path = tmp_path / "source.txt"
    path.write_text("hello", encoding="utf-8")
    document_id = uuid4()
    chunk = Chunk(uuid4(), document_id, "hello", "source.txt", None, None, None, None)

    class Parser:
        def parseDocument(self, value):
            assert value == str(path)
            return object()

    class Chunker:
        def chunk_doc(self, dl_doc, document):
            assert document.filename == "source.txt"
            return [chunk]

    class Embedder:
        def embed_document(self, text):
            assert text == "hello"
            return [0.25]

    class Store:
        def __init__(self):
            self.upserted = None

        def has_document(self, doc_hash):
            return False

        def upsert(self, chunks, vectors):
            self.upserted = (chunks, vectors)

    store = Store()
    result = IngestPipeline(Parser(), Chunker(), Embedder(), store).ingest_file(str(path))

    assert result["status"] == "indexed"
    assert result["chunks"] == 1
    assert result["hash"]
    assert store.upserted[1] == [[0.25]]
    assert store.upserted[0][0].hash == result["hash"]


def test_ingest_pipeline_skips_existing_file(tmp_path):
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("qdrant_client")
    from src.rag.ingest.ingestPipeline import IngestPipeline

    path = tmp_path / "source.txt"
    path.write_text("hello", encoding="utf-8")

    class Store:
        def has_document(self, doc_hash):
            assert len(doc_hash) == 64
            return True

    class FailingParser:
        def parseDocument(self, value):
            pytest.fail("existing document should not be parsed")

    result = IngestPipeline(FailingParser(), object(), object(), Store()).ingest_file(str(path))

    assert result["status"] == "skipped"
    assert result["reason"] == "already_indexed"
    assert result["hash"]


def test_ingest_pipeline_rejects_missing_file(tmp_path):
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("qdrant_client")
    from src.rag.ingest.ingestPipeline import IngestPipeline

    pipeline = IngestPipeline(object(), object(), object(), object())

    with pytest.raises(FileNotFoundError):
        pipeline.ingest_file(str(tmp_path / "missing.txt"))


def test_qdrant_distance_parser_supports_common_names():
    pytest.importorskip("qdrant_client")
    from src.rag.vectorstore.vecstore import QdrantVectorStore
    from qdrant_client.http import models as rest

    assert QdrantVectorStore._parse_distance("cos") == rest.Distance.COSINE
    assert QdrantVectorStore._parse_distance("inner_product") == rest.Distance.DOT
    assert QdrantVectorStore._parse_distance("unknown") == rest.Distance.EUCLID


def test_qdrant_upsert_validates_alignment():
    pytest.importorskip("qdrant_client")
    from src.rag.vectorstore.vecstore import QdrantVectorStore

    store = QdrantVectorStore.__new__(QdrantVectorStore)

    with pytest.raises(ValueError):
        store.upsert([], [[1.0]])


def test_qdrant_upsert_maps_chunks_to_points(monkeypatch):
    pytest.importorskip("qdrant_client")
    import src.rag.vectorstore.vecstore as store_module

    class Client:
        def __init__(self):
            self.received = None

        def upsert(self, **kwargs):
            self.received = kwargs

    client = Client()
    store = store_module.QdrantVectorStore.__new__(store_module.QdrantVectorStore)
    store.client = client
    store.collection_name = "test"
    document_id = uuid4()
    chunk = Chunk(uuid4(), document_id, "text", "file.pdf", 2, "Part", "Heading", "hash")

    store.upsert([chunk], [[0.1, 0.2]])

    point = client.received["points"][0]
    assert client.received["collection_name"] == "test"
    assert point.id == str(chunk.id)
    assert point.vector == [0.1, 0.2]
    assert point.payload["document_id"] == str(document_id)
    assert point.payload["hash"] == "hash"
