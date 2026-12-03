from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingServiceBase(ABC):
    """Abstract base for embedding services."""

    @abstractmethod
    def embed_document(self, text: str) -> list[float]:
        """Embed a document or long text block."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a query string."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts; implementations should override this with a batched version."""
        return [self.embed_document(text) for text in texts]


def embed_many(embedder, texts: list[str]) -> list[list[float]]:
    """Use the batched API when the embedder has one (duck-typed embedders may not)."""
    batch = getattr(embedder, "embed_documents", None)
    if callable(batch):
        return batch(texts)
    return [embedder.embed_document(text) for text in texts]
