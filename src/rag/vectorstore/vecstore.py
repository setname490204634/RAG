from typing import Iterable, List

from ..utils.dataclasses import Document, Chunk
from .base import VectorStoreBase

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest


class VectorStore(VectorStoreBase):
    def __init__(self):
        pass

    def create_collection(self, recreate: bool = False):
        raise NotImplementedError()

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]):
        raise NotImplementedError()

    def search(self, query_vec: list[float], limit: int = 10):
        raise NotImplementedError()

    def delete_document(self, doc_hash: str):
        raise NotImplementedError()

    def has_document(self, doc_hash: str) -> bool:
        raise NotImplementedError()


class QdrantVectorStore(VectorStore):
    def __init__(self, url: str = "http://localhost:6333", api_key: str | None = None, collection_name: str = "rag", vector_size: int = 1024, distance: str = "cosine"):
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.distance = self._parse_distance(distance)

    @staticmethod
    def _parse_distance(distance: str):
        d = distance.lower()
        if d in ("cosine", "cos"):
            return rest.Distance.COSINE
        if d in ("dot", "inner", "inner_product"):
            return rest.Distance.DOT
        return rest.Distance.EUCLID

    def create_collection(self, recreate: bool = False):
        params = rest.VectorParams(size=self.vector_size, distance=self.distance)

        try:
            existing = self.client.get_collection(self.collection_name)
            if existing and existing.vectors is not None and getattr(existing.vectors, "size", None) != self.vector_size:
                self.client.delete_collection(self.collection_name)
                recreate = True
        except Exception:
            pass

        if recreate:
            self.client.recreate_collection(collection_name=self.collection_name, vectors_config=params)
            return

        try:
            self.client.create_collection(collection_name=self.collection_name, vectors_config=params)
        except Exception:
            # collection may already exist
            pass

    def upsert(self, chunks: List[Chunk], vectors: List[List[float]]):
        if len(chunks) != len(vectors):
            raise ValueError("`chunks` and `vectors` must be the same length")

        points: List[rest.PointStruct] = []

        for chunk, vec in zip(chunks, vectors):
            payload = {
                "text": chunk.text,
                "file": chunk.file,
                "page": chunk.page,
                "heading": chunk.heading,
                "section": chunk.section,
                "hash": chunk.hash,
                "document_id": str(chunk.document_id),
            }

            points.append(rest.PointStruct(id=str(chunk.id), vector=vec, payload=payload))

        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, query_vec: List[float], limit: int = 10):
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        out = []
        for hit in results.points:
            out.append({
                "id": hit.id,
                "score": hit.score,
                "payload": hit.payload,
            })

        return out

    def delete_document(self, doc_hash: str):
        flt = rest.Filter(must=[rest.FieldCondition(key="hash", match=rest.MatchValue(value=doc_hash))])
        self.client.delete(collection_name=self.collection_name, filter=flt)

    def has_document(self, doc_hash: str) -> bool:
        try:
            flt = rest.Filter(must=[rest.FieldCondition(key="hash", match=rest.MatchValue(value=doc_hash))])
            cnt = self.client.count(collection_name=self.collection_name, filter=flt)
            return cnt.count > 0 if hasattr(cnt, "count") else bool(cnt)
        except Exception:
            return False

