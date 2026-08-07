from dataclasses import dataclass
from docling.chunking import HybridChunker

from dataclasses import dataclass


@dataclass(slots=True)
class Document:
    id: str
    filename: str


@dataclass(slots=True)
class Chunk:
    id: int
    document_id: str
    text: str
    page: int | None
    section: str | None
    heading: str | None


class Chunker:
    def __init__(self):
        self.chunker = HybridChunker()

    def chunk_doc(self, dl_doc, document: Document) -> list[Chunk]:
        chunks = []

        for idx, chunk in enumerate(self.chunker.chunk(dl_doc=dl_doc)):
            meta = chunk.meta

            headings = getattr(meta, "headings", [])

            chunks.append(
                Chunk(
                    id=idx,
                    document_id=document.id,
                    text=chunk.text,
                    page=getattr(meta, "page_no", None),
                    section=" > ".join(headings) if headings else None,
                    heading=headings[-1] if headings else None,
                )
            )

        return chunks