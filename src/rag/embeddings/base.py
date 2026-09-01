from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class EmbeddingServiceBase(ABC):
    """Abstract base for embedding services."""

    @abstractmethod
    def embed_document(self, text: str) -> list[float]:
        """Embed a document or long text block."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a query string."""
