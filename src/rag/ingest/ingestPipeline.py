from __future__ import annotations

from pathlib import Path
import hashlib
from uuid import uuid4
from typing import Dict, Any

from .parser import DocumentParser
from .chunker import Chunker
from ..embeddings.service import EmbeddingService
from ..vectorstore.vecstore import QdrantVectorStore
from ..vectorstore.base import VectorStoreBase
from ..embeddings.base import EmbeddingServiceBase
from .base import ParserBase, ChunkerBase
from ..utils.dataclasses import Document, Chunk


class IngestPipeline:
    def __init__(
        self,
        parser: ParserBase | None = None,
        chunker: ChunkerBase | None = None,
        embedder: EmbeddingServiceBase | None = None,
        store: VectorStoreBase | None = None,
        qdrant_url: str | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
    ):
        from ..config import get_runtime_config

        config = get_runtime_config()
        qdrant_cfg = config.get("qdrant", {})
        ingest_cfg = config.get("ingest", {})

        # allow passing base-class implementations for testability and flexibility
        self.parser: ParserBase = parser or DocumentParser()
        self.chunker: ChunkerBase = chunker or Chunker()
        self.embedder: EmbeddingServiceBase = embedder or EmbeddingService()

        if store is None:
            self.store: VectorStoreBase = QdrantVectorStore(
                url=qdrant_url or qdrant_cfg.get("url") or "http://localhost:6333",
                collection_name=collection_name or ingest_cfg.get("collection_name") or qdrant_cfg.get("collection_name") or "rag",
                vector_size=vector_size if vector_size is not None else qdrant_cfg.get("vector_size") or 1024,
            )
            self.store.create_collection()
        else:
            self.store = store

    @staticmethod
    def _file_hash(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8192), b""):
                h.update(chunk)

        return h.hexdigest()

    def ingest_file(self, path: str) -> Dict[str, Any]:
        path = Path(path)

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(path)

        doc_hash = self._file_hash(path)

        if self.store.has_document(doc_hash):
            return {"status": "skipped", "reason": "already_indexed", "hash": doc_hash}

        dl_doc = self.parser.parseDocument(str(path))

        doc = Document(id=uuid4(), filename=path.name)

        chunks = self.chunker.chunk_doc(dl_doc=dl_doc, document=doc)

        if not chunks:
            return {"status": "no_chunks", "hash": doc_hash}

        vectors = [self.embedder.embed_document(c.text) for c in chunks]

        # ensure each chunk carries the doc hash
        for c in chunks:
            if c.hash is None:
                c.hash = doc_hash

        self.store.upsert(chunks, vectors)

        return {"status": "indexed", "hash": doc_hash, "chunks": len(chunks)}
