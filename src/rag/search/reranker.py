from __future__ import annotations

from typing import Any

from .base import RerankerBase


class RerankerService(RerankerBase):
	"""Rerank retrieved chunks with a sentence-transformers cross-encoder."""

	MODEL_NAME = "BAAI/bge-reranker-v2-m3"
	MAX_INPUT_CHARS = 1600

	def __init__(self, model_name: str = MODEL_NAME):
		from sentence_transformers import CrossEncoder

		self.model = CrossEncoder(model_name)

	@classmethod
	def _truncate_text(cls, text: str) -> str:
		text = (text or "").strip()
		if len(text) <= cls.MAX_INPUT_CHARS:
			return text
		return text[: cls.MAX_INPUT_CHARS].rstrip()

	def rerank(
		self,
		query: str,
		chunks: list[dict[str, Any]],
	) -> list[dict[str, Any]]:
		if not chunks:
			return []

		pairs = [
			(
				self._truncate_text(query),
				self._truncate_text(chunk["text"]),
			)
			for chunk in chunks
		]
		scores = self.model.predict(pairs)
		ranked = sorted(
			zip(scores, chunks),
			key=lambda item: float(item[0]),
			reverse=True,
		)

		return [
			{**chunk, "rerank_score": float(score)}
			for score, chunk in ranked
		]
