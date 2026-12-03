from __future__ import annotations

import threading
from typing import Any

from ..config import get_runtime_config
from .base import RerankerBase


class RerankerService(RerankerBase):
	"""Rerank retrieved chunks with a sentence-transformers cross-encoder."""

	DEFAULT_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
	DEFAULT_MAX_INPUT_CHARS = 1600

	# Loaded cross-encoders, shared by every RerankerService instance (the model is ~2 GB).
	_models: dict[str, Any] = {}
	_models_lock = threading.Lock()

	def __init__(self, model_name: str | None = None, max_input_chars: int | None = None):
		config = get_runtime_config()
		self.model_name = model_name or config.get("reranker", {}).get("model_name") or self.DEFAULT_MODEL_NAME
		self.max_input_chars = max_input_chars if max_input_chars is not None else config.get("reranker", {}).get("max_input_chars") or self.DEFAULT_MAX_INPUT_CHARS
		self.model = self._load_model(self.model_name)

	@classmethod
	def _load_model(cls, model_name: str):
		with cls._models_lock:
			if model_name not in cls._models:
				from sentence_transformers import CrossEncoder

				cls._models[model_name] = CrossEncoder(model_name)
			return cls._models[model_name]

	@classmethod
	def _truncate_text(cls, text: str, max_chars: int | None = None) -> str:
		text = (text or "").strip()
		limit = max_chars if max_chars is not None else cls.DEFAULT_MAX_INPUT_CHARS
		if len(text) <= limit:
			return text
		return text[:limit].rstrip()

	def rerank(
		self,
		query: str,
		chunks: list[dict[str, Any]],
	) -> list[dict[str, Any]]:
		if not chunks:
			return []

		max_chars = getattr(self, "max_input_chars", self.DEFAULT_MAX_INPUT_CHARS)
		pairs = [
			(
				self._truncate_text(query, max_chars),
				self._truncate_text(chunk["text"], max_chars),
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
