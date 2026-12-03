from io import BytesIO
from pathlib import Path

from docling.datamodel.base_models import DocumentStream
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

from .base import ParserBase
from .tpl_converter import tpl_file_to_markdown


class DocumentParser(ParserBase):
    """Parses documents into Docling's document format."""

    def __init__(self):
        pipeline_options = PdfPipelineOptions()

        # Force CPU
        pipeline_options.accelerator_options.device = "cpu"

        # Disable torch.compile to avoid TorchDynamo issues
        pipeline_options.layout_options.engine_options.compile_model = False
        pipeline_options.picture_classification_options.engine_options.compile_model = False

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            }
        )

        self.parsers = {
            ".pdf": self._parse_pdf,
            ".docx": self._parse_docx,
            ".tpl": self._parse_tpl,
        }

    def parseDocument(self, path):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")

        parser = self.parsers.get(path.suffix.lower(), self._parse_generic)

        try:
            return parser(str(path))
        except Exception as e:
            return self._fallback_content(path, str(e))

    def _parse_pdf(self, path):
        result = self.converter.convert(path)
        return result.document

    def _parse_docx(self, path):
        result = self.converter.convert(path)
        return result.document

    def _parse_tpl(self, path):
        # Docling has no .tpl support: render the JSON template as Markdown first.
        markdown = tpl_file_to_markdown(path)
        stream = DocumentStream(name=f"{Path(path).stem}.md", stream=BytesIO(markdown.encode("utf-8")))
        result = self.converter.convert(stream)
        return result.document

    def _parse_generic(self, path):
        result = self.converter.convert(path)
        return result.document

    def _fallback_content(self, path: Path, reason: str):
        return {
            "path": str(path),
            "error": reason,
            "content": None,
        }