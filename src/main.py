from rag.ingest.parser import *

DOCPATH = "./documents/lokalni_RAG.docx"
# DOCPATH = "./documents/Team_Car_Racing.pdf"

parser = DocumentParser()
doc = parser.parseDocument(DOCPATH)

print(type(doc).__name__)
print(doc.export_to_markdown())