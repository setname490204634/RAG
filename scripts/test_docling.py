import os
import traceback

os.environ['TORCHDYNAMO_DISABLE'] = '1'

from docling.document_converter import DocumentConverter

print('import ok')
converter = DocumentConverter()
print('converter ok')

try:
    result = converter.convert('documents/Team_Car_Racing.pdf')
    print(type(result))
    print(result.document)
except Exception as e:
    traceback.print_exc()
