from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict
from uuid import uuid4

from ..embeddings.base import EmbeddingServiceBase, embed_many
from ..utils.dataclasses import Document
from ..utils.language import detect_language, language_from_filename
from ..vectorstore.base import VectorStoreBase
from .base import ChunkerBase, ParserBase

DEFAULT_DOC_SET = "default"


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
        documents_dir: str | Path | None = None,
    ):
        from ..config import get_runtime_config

        config = get_runtime_config()
        qdrant_cfg = config.get("qdrant", {})
        ingest_cfg = config.get("ingest", {})
        self.documents_dir = Path(documents_dir or config.get("documents_dir") or "./documents").resolve()

        # allow passing base-class implementations for testability and flexibility
        if parser is None:
            from .parser import DocumentParser

            parser = DocumentParser()
        if chunker is None:
            from .chunker import Chunker

            chunker = Chunker()
        if embedder is None:
            from ..embeddings.service import EmbeddingService

            embedder = EmbeddingService()
        self.parser: ParserBase = parser
        self.chunker: ChunkerBase = chunker
        self.embedder: EmbeddingServiceBase = embedder

        if store is None:
            from ..vectorstore.vecstore import QdrantVectorStore

            self.store: VectorStoreBase = QdrantVectorStore(
                url=qdrant_url or qdrant_cfg.get("url") or "http://localhost:6333",
                collection_name=collection_name or ingest_cfg.get("collection_name") or qdrant_cfg.get("collection_name") or "rag",
                vector_size=vector_size if vector_size is not None else qdrant_cfg.get("vector_size") or 1024,
            )
        else:
            self.store = store

    @staticmethod
    def _file_hash(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8192), b""):
                h.update(chunk)

        return h.hexdigest()

    def doc_set_for(self, path: Path) -> str:
        """Document set = first folder below the documents directory (documents/law-cz/x.pdf -> "law-cz").

        Files directly in the documents directory get "default"; files outside it use
        their parent folder name (e.g. "documentsStorage").
        """
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(self.documents_dir)
        except ValueError:
            return resolved.parent.name or DEFAULT_DOC_SET
        return relative.parts[0] if len(relative.parts) > 1 else DEFAULT_DOC_SET

    def ingest_file(self, path: str, doc_set: str | None = None) -> Dict[str, Any]:
        path = Path(path)

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(path)

        doc_hash = self._file_hash(path)

        if self.store.has_document(doc_hash):
            has_source = getattr(self.store, "has_source", None)
            if not callable(has_source) or has_source(doc_hash, str(path.resolve())):
                return {"status": "skipped", "reason": "already_indexed", "hash": doc_hash}
            # Identical content is already indexed under another file: index it only once,
            # but drop any older chunks of this path (e.g. a previous version or legacy chunks).
            self.store.delete_source(str(path.resolve()), path.name)
            return {"status": "skipped", "reason": "duplicate_content", "hash": doc_hash}

        dl_doc = self.parser.parseDocument(str(path))

        # parser returns a fallback dict when the file could not be converted
        if isinstance(dl_doc, dict) and dl_doc.get("error"):
            return {"status": "error", "error": dl_doc["error"], "hash": doc_hash}

        doc = Document(id=uuid4(), filename=path.name)

        chunks = self.chunker.chunk_doc(dl_doc=dl_doc, document=doc)

        if not chunks:
            return {"status": "no_chunks", "hash": doc_hash}

        source_path = str(path.resolve())
        resolved_doc_set = doc_set or self.doc_set_for(path)
        file_language = language_from_filename(path.name)
        document_language = file_language or detect_language(" ".join(c.text for c in chunks[:20]))

        for index, c in enumerate(chunks):
            if c.hash is None:
                c.hash = doc_hash
            c.doc_hash = doc_hash
            c.source_path = source_path
            c.chunk_index = index
            c.doc_set = resolved_doc_set
            # Documents are monolingual (translations are separate files), so use the document language.
            c.lang = document_language

        vectors = embed_many(self.embedder, [c.text for c in chunks])

        # A changed file replaces its previous version instead of being added next to it.
        delete_source = getattr(self.store, "delete_source", None)
        if callable(delete_source):
            try:
                delete_source(source_path, path.name)
            except NotImplementedError:
                pass

        self.store.upsert(chunks, vectors)

        return {
            "status": "indexed",
            "hash": doc_hash,
            "chunks": len(chunks),
            "lang": document_language,
            "doc_set": resolved_doc_set,
        }

    def remove_file(self, path: str | Path) -> None:
        """Remove a deleted source file from the index."""
        path = Path(path)
        self.store.delete_source(str(path.resolve()), path.name)
