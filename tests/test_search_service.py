from rag.search import SearchPipeline, SearchService
from rag.mcp.server import search_documents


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

    import rag.mcp.server as server_module

    monkeypatch.setattr(server_module, "search_service", DummyService())

    result = search_documents("test query", limit=2)

    assert result == [
        {
            "text": "hello world",
            "source": "rapport.pdf",
            "page": 7,
            "heading": "Section 1",
            "score": 0.91,
        }
    ]
