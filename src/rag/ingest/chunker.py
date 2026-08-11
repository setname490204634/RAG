from dataclasses import dataclass
from uuid import UUID, uuid4

from docling.chunking import HybridChunker


@dataclass(slots=True)
class Document:
    id: UUID
    filename: str


@dataclass(slots=True)
class Chunk:
    id: UUID
    document_id: UUID
    text: str
    page: int | None
    section: str | None
    heading: str | None


class Chunker:
    def __init__(self):
        self.chunker = HybridChunker()

    def chunk_doc(
        self,
        dl_doc,
        document: Document,
    ) -> list[Chunk]:

        chunks = []

        for chunk in self.chunker.chunk(dl_doc=dl_doc):
            meta = chunk.meta
            headings = getattr(meta, "headings", [])

            page = self._get_page(chunk)

            chunks.append(
                Chunk(
                    id=uuid4(),
                    document_id=document.id,
                    text=chunk.text,
                    page=page,
                    section=(
                        " > ".join(headings)
                        if headings
                        else None
                    ),
                    heading=(
                        headings[-1]
                        if headings
                        else None
                    ),
                )
            )

        return chunks

    @staticmethod
    def _get_page(chunk) -> int | None:
        doc_items = getattr(chunk.meta, "doc_items", [])

        for item in doc_items:
            provenance = getattr(item, "prov", [])

            for prov in provenance:
                page_no = getattr(prov, "page_no", None)

                if page_no is not None:
                    return page_no

        return None