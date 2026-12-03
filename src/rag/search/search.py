from __future__ import annotations

from typing import Any

from ..config import get_runtime_config
from ..embeddings.base import EmbeddingServiceBase
from ..vectorstore.base import VectorStoreBase
from .base import RerankerBase, SearchBase


DEFAULT_SEARCH_LIMIT = 5
DEFAULT_RETRIEVAL_LIMIT = 20
DEFAULT_MAX_CHUNKS_PER_FILE = 2


class SearchPipeline(SearchBase):
	"""Embed a query, retrieve candidates, rerank them and return a diverse top-k."""

	def __init__(
		self,
		embedder: EmbeddingServiceBase | None = None,
		store: VectorStoreBase | None = None,
		reranker: RerankerBase | None = None,
		qdrant_url: str | None = None,
		collection_name: str | None = None,
		search_limit: int | None = None,
		retrieval_limit: int | None = None,
		max_chunks_per_file: int | None = None,
	):
		config = get_runtime_config()
		qdrant_cfg = config.get("qdrant", {})
		search_cfg = config.get("search", {})
		self.search_limit = search_limit if search_limit is not None else search_cfg.get("limit") or DEFAULT_SEARCH_LIMIT
		self.retrieval_limit = retrieval_limit if retrieval_limit is not None else search_cfg.get("retrieval_limit") or DEFAULT_RETRIEVAL_LIMIT
		self.max_chunks_per_file = (
			max_chunks_per_file
			if max_chunks_per_file is not None
			else search_cfg.get("max_chunks_per_file", DEFAULT_MAX_CHUNKS_PER_FILE)
		)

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
		if reranker is None:
			from .reranker import RerankerService

			reranker = RerankerService()
		self.reranker = reranker

	def search(
		self,
		query: str,
		limit: int | None = None,
		filters: dict[str, Any] | None = None,
	) -> list[dict[str, Any]]:
		"""Search the index.

		`filters` may contain `filename`, `language` and `doc_set` (exact matches).
		"""
		if not query or not query.strip():
			raise ValueError("`query` must not be empty")
		resolved_limit = self.search_limit if limit is None else limit
		if not 1 <= resolved_limit <= self.search_limit:
			raise ValueError(f"`limit` must be between 1 and {self.search_limit}")

		query_vector = self.embedder.embed_query(query)
		active_filters = {key: value for key, value in (filters or {}).items() if value not in (None, "")}
		if active_filters:
			hits = self.store.search(query_vector, limit=self.retrieval_limit, filters=active_filters)
		else:
			hits = self.store.search(query_vector, limit=self.retrieval_limit)
		chunks = [self._to_chunk(hit) for hit in hits]

		ranked = self.reranker.rerank(query, chunks)
		return self._diversify(ranked, resolved_limit)

	def _diversify(self, ranked: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
		"""Drop duplicate texts and keep at most `max_chunks_per_file` chunks per file.

		If the cap leaves fewer than `limit` results, the best skipped chunks fill the gap,
		so the cap never reduces the number of results.
		"""
		selected: list[dict[str, Any]] = []
		skipped: list[dict[str, Any]] = []
		seen_texts: set[str] = set()
		per_file: dict[str, int] = {}
		cap = self.max_chunks_per_file or 0

		for chunk in ranked:
			text_key = " ".join(str(chunk.get("text") or "").split())
			if text_key in seen_texts:
				continue
			seen_texts.add(text_key)
			file_key = str((chunk.get("metadata") or {}).get("file") or chunk.get("id"))
			if cap and per_file.get(file_key, 0) >= cap:
				skipped.append(chunk)
				continue
			per_file[file_key] = per_file.get(file_key, 0) + 1
			selected.append(chunk)
			if len(selected) == limit:
				return selected

		filled = selected + skipped[: limit - len(selected)]
		# Keep the reranker's order.
		order = {id(chunk): index for index, chunk in enumerate(ranked)}
		return sorted(filled, key=lambda chunk: order[id(chunk)])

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
