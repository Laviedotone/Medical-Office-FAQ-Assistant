"""
tests/test_loader_registry.py
-------------------------------
Tests for the LoaderRegistry (OCP).
Uses a MockLoader to prove extension without modification.
"""

import pytest
from pathlib import Path
from typing import List, Dict
from unittest.mock import patch, MagicMock

from src.interfaces.base_loader import BaseLoader
from src.loaders.loader_registry import LoaderRegistry


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

class MockLoader(BaseLoader):
    """Fake loader that returns canned data — no real file I/O."""

    def __init__(self, pages: List[Dict]):
        self._pages = pages

    def load(self, file_path: Path) -> List[Dict]:
        return self._pages


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLoaderRegistry:

    def test_register_and_load_single_extension(self, tmp_path):
        """Registered loader is called for matching extension."""
        fake_pages = [{"text": "hello world", "source": "doc.txt", "page": 1}]
        loader = MockLoader(fake_pages)

        registry = LoaderRegistry()
        registry.register(".txt", loader)

        # Create a real dummy file so load_directory sees it
        (tmp_path / "doc.txt").write_text("ignored — MockLoader returns canned data")

        result = registry.load_directory(tmp_path)
        assert result == fake_pages

    def test_unknown_extension_skipped(self, tmp_path):
        """Files whose extension has no loader are silently skipped."""
        registry = LoaderRegistry()
        # No loaders registered
        (tmp_path / "report.csv").write_text("col1,col2\n1,2")

        result = registry.load_directory(tmp_path)
        assert result == []

    def test_multiple_extensions(self, tmp_path):
        """Multiple loaders combine their results."""
        txt_pages  = [{"text": "txt content",  "source": "a.txt",  "page": 1}]
        pdf_pages  = [{"text": "pdf content",  "source": "b.pdf",  "page": 1}]

        registry = LoaderRegistry()
        registry.register(".txt", MockLoader(txt_pages))
        registry.register(".pdf", MockLoader(pdf_pages))

        (tmp_path / "a.txt").write_text("x")
        (tmp_path / "b.pdf").write_bytes(b"%PDF-1.4 fake")

        result = registry.load_directory(tmp_path)
        assert len(result) == 2
        texts = {r["text"] for r in result}
        assert "txt content" in texts
        assert "pdf content" in texts

    def test_empty_directory(self, tmp_path):
        """Empty directory returns empty list."""
        registry = LoaderRegistry()
        assert registry.load_directory(tmp_path) == []

    def test_extension_case_insensitive(self, tmp_path):
        """'.TXT' and '.txt' should match the same loader."""
        fake_pages = [{"text": "upper", "source": "FILE.TXT", "page": 1}]
        registry = LoaderRegistry()
        registry.register(".txt", MockLoader(fake_pages))

        (tmp_path / "FILE.TXT").write_text("x")
        result = registry.load_directory(tmp_path)
        assert result == fake_pages

    def test_ocp_new_loader_no_modification(self):
        """
        OCP demonstration: adding a new loader does NOT require changing
        LoaderRegistry source code — only calling register().
        """
        class CSVLoader(BaseLoader):
            def load(self, file_path: Path) -> List[Dict]:
                return [{"text": "csv row", "source": file_path.name, "page": 1}]

        registry = LoaderRegistry()
        registry.register(".csv", CSVLoader())
        # If we reached here without editing loader_registry.py → OCP holds
        assert ".csv" in registry._registry
