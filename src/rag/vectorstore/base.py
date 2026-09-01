from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..utils.dataclasses import Chunk


class VectorStoreBase(ABC):
    @abstractmethod
    def create_collection(self, recreate: bool = False):
        pass

    @abstractmethod
    def upsert(self, chunks: List[Chunk], vectors: List[List[float]]):
        pass

    @abstractmethod
    def search(self, query_vec: List[float], limit: int = 10):
        pass

    @abstractmethod
    def delete_document(self, doc_hash: str):
        pass

    @abstractmethod
    def has_document(self, doc_hash: str) -> bool:
        pass
