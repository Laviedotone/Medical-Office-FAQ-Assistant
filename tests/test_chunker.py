"""
tests/test_chunker.py
----------------------
Tests for DocumentChunker (SRP — pure unit tests, no I/O).
"""

import pytest
from src.chunker import DocumentChunker


class TestDocumentChunker:

    def _make_page(self, text: str, source: str = "test.txt", page: int = 1):
        return {"text": text, "source": source, "page": page}

    def test_short_text_single_chunk(self):
        """Text shorter than chunk_size produces exactly one chunk."""
        chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
        pages = [self._make_page("Short text.")]
        chunks = chunker.chunk(pages)
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Short text."

    def test_long_text_multiple_chunks(self):
        """Text longer than chunk_size is split into multiple chunks."""
        chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
        long_text = "A" * 350
        pages = [self._make_page(long_text)]
        chunks = chunker.chunk(pages)
        assert len(chunks) > 1

    def test_metadata_preserved(self):
        """source and page metadata flow through into each chunk."""
        chunker = DocumentChunker(chunk_size=500, chunk_overlap=50)
        pages = [self._make_page("Some text.", source="handbook.pdf", page=3)]
        chunks = chunker.chunk(pages)
        assert chunks[0]["source"] == "handbook.pdf"
        assert chunks[0]["page"] == 3

    def test_chunk_index_increments(self):
        """Chunk index within a page increments correctly."""
        chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
        pages = [self._make_page("X" * 200)]
        chunks = chunker.chunk(pages)
        for i, chunk in enumerate(chunks):
            assert chunk["chunk"] == i

    def test_empty_text_skipped(self):
        """Pages with empty text produce no chunks."""
        chunker = DocumentChunker()
        pages = [self._make_page("   ")]
        chunks = chunker.chunk(pages)
        assert chunks == []

    def test_multiple_pages(self):
        """Multiple pages all produce chunks; metadata per page is correct."""
        chunker = DocumentChunker(chunk_size=500, chunk_overlap=50)
        pages = [
            self._make_page("Page one content.", source="doc.pdf", page=1),
            self._make_page("Page two content.", source="doc.pdf", page=2),
        ]
        chunks = chunker.chunk(pages)
        sources_pages = [(c["source"], c["page"]) for c in chunks]
        assert ("doc.pdf", 1) in sources_pages
        assert ("doc.pdf", 2) in sources_pages
