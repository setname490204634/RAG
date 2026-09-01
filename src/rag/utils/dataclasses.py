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
