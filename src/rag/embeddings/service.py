from sentence_transformers import SentenceTransformer

from ..config import get_runtime_config
from .base import EmbeddingServiceBase


class EmbeddingService(EmbeddingServiceBase):
    _instance = None
    _model = None

    DEFAULT_MODEL_NAME = "BAAI/bge-m3"
    BATCH_SIZE = 32

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def __init__(self, model_name: str | None = None):
        config = get_runtime_config()
        resolved_model = model_name or config.get("embedder", {}).get("model_name") or self.DEFAULT_MODEL_NAME
        self.model_name = resolved_model

        if self._model is None:
            # Stored on the class so the singleton keeps one loaded model.
            type(self)._model = SentenceTransformer(self.model_name)

    def embed_document(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(
            texts,
            batch_size=self.BATCH_SIZE,
            normalize_embeddings=True,
        )
        return [row.tolist() for row in embeddings]
