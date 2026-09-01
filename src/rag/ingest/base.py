from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..utils.dataclasses import Document, Chunk


class ChunkerBase(ABC):
    """Abstract base for chunkers."""

    @abstractmethod
    def chunk_doc(self, dl_doc, document: Document) -> list[Chunk]:
        """Convert a docling document into a list of `Chunk` objects."""


class ParserBase(ABC):
    """Abstract base for document parsers."""

    @abstractmethod
    def parseDocument(self, path):
        """Parse a file at `path` into a docling document or fallback dict."""
