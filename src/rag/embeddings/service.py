from sentence_transformers import SentenceTransformer

from .base import EmbeddingServiceBase


class EmbeddingService(EmbeddingServiceBase):
    _instance = None
    _model = None

    MODEL_NAME = "BAAI/bge-m3"

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def __init__(self):
        if self._model is None:
            self._model = SentenceTransformer(self.MODEL_NAME)

    def embed_document(self, text: str) -> list[float]:
        embedding = self._model.encode(
            text,
            normalize_embeddings=True,
        )

        return embedding.tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self._model.encode(
            text,
            normalize_embeddings=True,
        )

        return embedding.tolist()