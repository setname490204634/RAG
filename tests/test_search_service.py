from src.rag.search import SearchPipeline, SearchService
from src.rag.mcp.server import search_documents


def test_search_service_alias():
    assert SearchService is SearchPipeline


def test_search_documents_returns_expected_fields(monkeypatch):
    class DummyService:
        def search(self, query: str, limit: int = 5):
            assert query == "test query"
            assert limit == 2
            return [
                {
                    "text": "hello world",
                    "metadata": {
                        "file": "rapport.pdf",
                        "page": 7,
                        "heading": "Section 1",
                    },
                    "score": 0.91,
                }
            ]

    import src.rag.mcp.server as server_module

    monkeypatch.setattr(server_module, "search_service", DummyService())

    result = search_documents("test query", limit=2)

    assert result == [
        {
            "text": "hello world",
            "source": "rapport.pdf",
            "page": 7,
            "heading": "Section 1",
            "section": None,
            "score": 0.91,
        }
    ]


def test_reranker_truncates_long_input_text():
    class DummyModel:
        def predict(self, pairs):
            texts = [text for _, text in pairs]
            assert all(len(text) <= 1600 for text in texts)
            return [0.5 for _ in texts]

    from src.rag.search.reranker import RerankerService

    service = RerankerService.__new__(RerankerService)
    service.model = DummyModel()

    long_text = "A" * 5000
    results = service.rerank("query", [{"text": long_text}])

    assert len(results) == 1
    assert len(results[0]["text"]) == 5000
    assert results[0]["rerank_score"] == 0.5
