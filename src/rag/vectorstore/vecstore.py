from __future__ import annotations

from collections import Counter
from typing import Any, List

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

from ..config import get_runtime_config
from ..utils.dataclasses import Chunk
from .base import VectorStoreBase

# Payload fields that are filtered on; they get a keyword index.
INDEXED_FIELDS = ("file", "lang", "doc_set", "source_path", "doc_hash")
# Public filter names -> payload keys.
FILTER_KEYS = {"filename": "file", "file": "file", "language": "lang", "lang": "lang", "doc_set": "doc_set"}


def build_filter(filters: dict[str, Any] | None) -> rest.Filter | None:
    conditions = []
    for name, value in (filters or {}).items():
        if value in (None, ""):
            continue
        key = FILTER_KEYS.get(name, name)
        conditions.append(rest.FieldCondition(key=key, match=rest.MatchValue(value=value)))
    return rest.Filter(must=conditions) if conditions else None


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
    def __init__(self, url: str | None = None, api_key: str | None = None, collection_name: str | None = None, vector_size: int | None = None, distance: str | None = None):
        config = get_runtime_config()
        qdrant_cfg = config.get("qdrant", {})

        self.client = QdrantClient(url=url or qdrant_cfg.get("url") or "http://localhost:6333", api_key=api_key or qdrant_cfg.get("api_key"))
        self.collection_name = collection_name or qdrant_cfg.get("collection_name") or "rag"
        self.vector_size = vector_size if vector_size is not None else qdrant_cfg.get("vector_size") or 1024
        self.distance = self._parse_distance(distance or qdrant_cfg.get("distance") or "cosine")
        self.create_collection()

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
            exists = True
        except Exception:
            existing, exists = None, False

        if exists and not recreate:
            vectors = getattr(getattr(getattr(existing, "config", None), "params", None), "vectors", None)
            if getattr(vectors, "size", self.vector_size) != self.vector_size:
                recreate = True

        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(collection_name=self.collection_name, vectors_config=params)

        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        try:
            schema = self.client.get_collection(self.collection_name).payload_schema or {}
        except Exception:
            schema = {}
        for field in INDEXED_FIELDS:
            if field in schema:
                continue
            try:
                self.client.create_payload_index(self.collection_name, field_name=field, field_schema=rest.PayloadSchemaType.KEYWORD)
            except Exception:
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
                "doc_hash": chunk.doc_hash,
                "source_path": chunk.source_path,
                "chunk_index": chunk.chunk_index,
                "lang": chunk.lang,
                "doc_set": chunk.doc_set,
            }

            points.append(rest.PointStruct(id=str(chunk.id), vector=vec, payload=payload))

        for start in range(0, len(points), 256):
            self.client.upsert(collection_name=self.collection_name, points=points[start:start + 256])

    def search(self, query_vec: List[float], limit: int = 10, filters: dict[str, Any] | None = None):
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=build_filter(filters),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        return [{"id": hit.id, "score": hit.score, "payload": hit.payload} for hit in results.points]

    def delete_document(self, doc_hash: str):
        flt = rest.Filter(must=[rest.FieldCondition(key="doc_hash", match=rest.MatchValue(value=doc_hash))])
        self.client.delete(collection_name=self.collection_name, points_selector=rest.FilterSelector(filter=flt))

    def has_document(self, doc_hash: str) -> bool:
        """True when a file with exactly this content hash is already indexed."""
        try:
            flt = rest.Filter(must=[rest.FieldCondition(key="doc_hash", match=rest.MatchValue(value=doc_hash))])
            return self.client.count(collection_name=self.collection_name, count_filter=flt, exact=True).count > 0
        except Exception:
            return False

    def has_source(self, doc_hash: str, source_path: str) -> bool:
        """True when this exact file (path + content) is indexed."""
        flt = rest.Filter(must=[
            rest.FieldCondition(key="doc_hash", match=rest.MatchValue(value=doc_hash)),
            rest.FieldCondition(key="source_path", match=rest.MatchValue(value=source_path)),
        ])
        return self.client.count(collection_name=self.collection_name, count_filter=flt, exact=True).count > 0

    def delete_source(self, source_path: str, filename: str | None = None) -> None:
        """Remove every chunk of a source file, including legacy chunks that only stored the file name."""
        should: list[Any] = [rest.FieldCondition(key="source_path", match=rest.MatchValue(value=source_path))]
        if filename:
            should.append(rest.Filter(must=[
                rest.FieldCondition(key="file", match=rest.MatchValue(value=filename)),
                rest.IsEmptyCondition(is_empty=rest.PayloadField(key="source_path")),
            ]))
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=rest.FilterSelector(filter=rest.Filter(should=should)),
        )

    def scroll_payloads(self, fields: list[str], filters: dict[str, Any] | None = None):
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection_name,
                scroll_filter=build_filter(filters),
                limit=2000,
                offset=offset,
                with_payload=fields,
                with_vectors=False,
            )
            for point in points:
                yield point.payload or {}
            if offset is None:
                break

    def summarize(self) -> dict[str, Any]:
        """Per-file chunk counts plus language and document-set breakdowns."""
        files: dict[str, dict[str, Any]] = {}
        languages: Counter[str] = Counter()
        doc_sets: Counter[str] = Counter()
        for payload in self.scroll_payloads(["file", "lang", "doc_set"]):
            name = str(payload.get("file") or "<unknown>")
            entry = files.setdefault(name, {"filename": name, "chunks": 0, "lang": payload.get("lang"), "doc_set": payload.get("doc_set")})
            entry["chunks"] += 1
            languages[str(payload.get("lang") or "unknown")] += 1
            doc_sets[str(payload.get("doc_set") or "unknown")] += 1
        return {
            "collection": self.collection_name,
            "total_chunks": sum(item["chunks"] for item in files.values()),
            "document_count": len(files),
            "languages": dict(languages),
            "doc_sets": dict(doc_sets),
            "documents": sorted(files.values(), key=lambda item: item["filename"]),
        }

    def get_document_chunks(self, filename: str) -> list[dict[str, Any]]:
        """All chunks of one file, in document order when `chunk_index` is available."""
        chunks = list(self.scroll_payloads(
            ["text", "file", "page", "heading", "section", "chunk_index", "lang", "doc_set"],
            filters={"file": filename},
        ))
        chunks.sort(key=lambda item: (item.get("chunk_index") is None, item.get("chunk_index") or 0, item.get("page") or 0))
        return chunks
