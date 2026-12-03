from dataclasses import dataclass
from uuid import UUID


@dataclass(slots=True)
class Document:
    id: UUID
    filename: str


@dataclass(slots=True)
class Chunk:
    id: UUID
    document_id: UUID
    text: str
    file: str | None
    page: int | None
    section: str | None
    heading: str | None
    hash: str | None
    # Document-level metadata (filled in by the ingest pipeline).
    doc_hash: str | None = None
    source_path: str | None = None
    chunk_index: int | None = None
    lang: str | None = None
    doc_set: str | None = None
