from __future__ import annotations

from typing import Any

from ..embeddings.base import EmbeddingServiceBase
from ..vectorstore.base import VectorStoreBase
from .base import RerankerBase, SearchBase
from .reranker import RerankerService


SEARCH_LIMIT = 5
RETRIEVAL_LIMIT = 20


class SearchPipeline(SearchBase):
	"""Embed a query, retrieve 20 chunks, rerank them, and return the top 5."""

	def __init__(
		self,
		embedder: EmbeddingServiceBase | None = None,
		store: VectorStoreBase | None = None,
		reranker: RerankerBase | None = None,
		qdrant_url: str = "http://localhost:6333",
		collection_name: str = "rag",
	):
		if embedder is None:
			from ..embeddings.service import EmbeddingService

			embedder = EmbeddingService()
		if store is None:
			from ..vectorstore.vecstore import QdrantVectorStore

			store = QdrantVectorStore(
				url=qdrant_url,
				collection_name=collection_name,
			)

		self.embedder = embedder
		self.store = store
		self.reranker = reranker or RerankerService()

	def search(self, query: str, limit: int = SEARCH_LIMIT) -> list[dict[str, Any]]:
		if not query or not query.strip():
			raise ValueError("`query` must not be empty")
		if not 1 <= limit <= SEARCH_LIMIT:
			raise ValueError(f"`limit` must be between 1 and {SEARCH_LIMIT}")

		query_vector = self.embedder.embed_query(query)
		hits = self.store.search(query_vector, limit=RETRIEVAL_LIMIT)
		chunks = [self._to_chunk(hit) for hit in hits]

		return self.reranker.rerank(query, chunks)[:limit]

	@staticmethod
	def _to_chunk(hit: dict[str, Any]) -> dict[str, Any]:
		payload = hit.get("payload") or {}
		text = payload.get("text", "")
		metadata = {key: value for key, value in payload.items() if key != "text"}

		return {
			"id": hit.get("id"),
			"score": hit.get("score"),
			"text": text,
			"metadata": metadata,
		}


# Short alias for callers that do not need to distinguish the implementation.
Search = SearchPipeline
SearchService = SearchPipeline
