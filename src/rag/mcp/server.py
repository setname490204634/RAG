from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from rag.search import SearchService

mcp = FastMCP("RAG Search Server")
search_service: Any | None = None


def _get_search_service() -> Any:
    global search_service
    if search_service is None:
        search_service = SearchService()
    return search_service


@mcp.tool()
def search_documents(query: str, limit: int = 5) -> list[dict[str, object]]:
    """Search indexed documents and return the most relevant text chunks."""
    if not query or not query.strip():
        raise ValueError("`query` must not be empty")

    results = _get_search_service().search(query=query, limit=limit)

    formatted = []
    for item in results:
        metadata = item.get("metadata") or {}
        score = item.get("rerank_score", item.get("score"))

        formatted.append(
            {
                "text": item.get("text", ""),
                "source": metadata.get("file") or metadata.get("source") or "",
                "page": metadata.get("page"),
                "heading": metadata.get("heading"),
                "score": score,
            }
        )

    return formatted


if __name__ == "__main__":
    mcp.run()
