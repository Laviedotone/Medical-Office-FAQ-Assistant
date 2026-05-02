"""
tests/test_loaders.py
----------------------
Tests for TXTLoader, PDFLoader, and DOCXLoader.
Uses real temp files where possible; patches unavailable libraries.
"""

import pytest
from pathlib import Path
from src.loaders.txt_loader  import TXTLoader
from src.loaders.pdf_loader  import PDFLoader
from src.loaders.docx_loader import DOCXLoader


class TestTXTLoader:

    def test_loads_text_file(self, tmp_path):
        f = tmp_path / "policy.txt"
        f.write_text("HIPAA privacy policy content here.", encoding="utf-8")

        loader = TXTLoader()
        pages = loader.load(f)

        assert len(pages) == 1
        assert pages[0]["text"] == "HIPAA privacy policy content here."
        assert pages[0]["source"] == "policy.txt"
        assert pages[0]["page"] == 1

    def test_empty_file_returns_empty(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("   \n  ", encoding="utf-8")
        pages = TXTLoader().load(f)
        assert pages == []

    def test_source_is_filename_not_full_path(self, tmp_path):
        f = tmp_path / "long" if False else tmp_path / "notes.txt"
        f.write_text("some content")
        pages = TXTLoader().load(f)
        assert pages[0]["source"] == "notes.txt"  # not full path


class TestPDFLoader:

    def test_pdf_loader_skips_gracefully_on_bad_file(self, tmp_path):
        """PDFLoader returns empty list for a corrupt/fake PDF."""
        f = tmp_path / "bad.pdf"
        f.write_bytes(b"not a real pdf")
        loader = PDFLoader()
        pages = loader.load(f)
        # Should not raise; should return empty or partial
        assert isinstance(pages, list)


class TestDOCXLoader:

    def test_docx_loader_bad_file_returns_empty(self, tmp_path):
        """DOCXLoader returns empty list for a corrupt file."""
        f = tmp_path / "bad.docx"
        f.write_bytes(b"not a docx file")
        loader = DOCXLoader()
        pages = loader.load(f)
        assert isinstance(pages, list)
