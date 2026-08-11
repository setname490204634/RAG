from pathlib import Path
from uuid import uuid4

from rag.ingest.parser import DocumentParser
from rag.ingest.chunker import Document, Chunker


DOCUMENTS_DIR = Path("./documents")


def main():
    parser = DocumentParser()
    chunker = Chunker()

    for file_path in DOCUMENTS_DIR.iterdir():

        if not file_path.is_file():
            continue

        print("\n" + "=" * 100)
        print(f"FILE: {file_path.name}")
        print("=" * 100)

        document = Document(
            id=uuid4(),
            filename=file_path.name,
        )

        try:
            doc = parser.parseDocument(str(file_path))

            chunks = chunker.chunk_doc(
                dl_doc=doc,
                document=document,
            )

            print(f"Document ID: {document.id}")
            print(f"Chunks: {len(chunks)}")

            for chunk in chunks:
                print("\n" + "-" * 100)
                print(f"Chunk ID:   {chunk.id}")
                print(f"Document:   {chunk.document_id}")
                print(f"Page:       {chunk.page}")
                print(f"Section:    {chunk.section}")
                print(f"Heading:    {chunk.heading}")
                print("-" * 100)
                print(chunk.text)

        except Exception as e:
            print(f"ERROR processing {file_path.name}: {e}")


if __name__ == "__main__":
    main()