from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class SearchBase(ABC):
    """Interface for text search implementations."""

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Return the best matching chunks for a query."""


class RerankerBase(ABC):
    """Interface for reranking retrieved chunks."""

    @abstractmethod
    def rerank(self, query: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return chunks ordered by relevance."""