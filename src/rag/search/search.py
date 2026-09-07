from __future__ import annotations

from typing import Any

from ..config import get_runtime_config
from ..embeddings.base import EmbeddingServiceBase
from ..vectorstore.base import VectorStoreBase
from .base import RerankerBase, SearchBase
from .reranker import RerankerService


DEFAULT_SEARCH_LIMIT = 5
DEFAULT_RETRIEVAL_LIMIT = 20


class SearchPipeline(SearchBase):
	"""Embed a query, retrieve 20 chunks, rerank them, and return the top 5."""

	def __init__(
		self,
		embedder: EmbeddingServiceBase | None = None,
		store: VectorStoreBase | None = None,
		reranker: RerankerBase | None = None,
		qdrant_url: str | None = None,
		collection_name: str | None = None,
		search_limit: int | None = None,
		retrieval_limit: int | None = None,
	):
		config = get_runtime_config()
		qdrant_cfg = config.get("qdrant", {})
		search_cfg = config.get("search", {})
		self.search_limit = search_limit if search_limit is not None else search_cfg.get("limit") or DEFAULT_SEARCH_LIMIT
		self.retrieval_limit = retrieval_limit if retrieval_limit is not None else search_cfg.get("retrieval_limit") or DEFAULT_RETRIEVAL_LIMIT

		if embedder is None:
			from ..embeddings.service import EmbeddingService

			embedder = EmbeddingService()
		if store is None:
			from ..vectorstore.vecstore import QdrantVectorStore

			store = QdrantVectorStore(
				url=qdrant_url or qdrant_cfg.get("url") or "http://localhost:6333",
				collection_name=collection_name or qdrant_cfg.get("collection_name") or "rag",
			)

		self.embedder = embedder
		self.store = store
		if hasattr(self.store, "create_collection"):
			self.store.create_collection()
		self.reranker = reranker or RerankerService()

	def search(self, query: str, limit: int | None = None) -> list[dict[str, Any]]:
		if not query or not query.strip():
			raise ValueError("`query` must not be empty")
		resolved_limit = self.search_limit if limit is None else limit
		if not 1 <= resolved_limit <= self.search_limit:
			raise ValueError(f"`limit` must be between 1 and {self.search_limit}")

		query_vector = self.embedder.embed_query(query)
		hits = self.store.search(query_vector, limit=self.retrieval_limit)
		chunks = [self._to_chunk(hit) for hit in hits]

		return self.reranker.rerank(query, chunks)[:resolved_limit]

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
