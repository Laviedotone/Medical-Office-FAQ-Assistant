"""
src/loaders/loader_registry.py
--------------------------------
Registry that maps file extensions to their loader instances.

SOLID Principle Applied: Open/Closed Principle (OCP)
------------------------------------------------------
BEFORE (Project 1 — violated OCP):
    class DocumentLoader:
        def load_file(self, path):
            if path.suffix == ".pdf":
                # pdf logic inline
            elif path.suffix == ".docx":
                # docx logic inline
            elif path.suffix == ".txt":
                # txt logic inline
            # Adding a new format requires editing this method ← CLOSED violation

AFTER (Project 2 — OCP compliant):
    registry = LoaderRegistry()
    registry.register(".csv", CSVLoader())   # ← extend without modifying
    registry.register(".md",  MDLoader())    # ← extend without modifying

The LoaderRegistry itself never changes when new formats are added.
Each format is isolated in its own class (also SRP).
"""

from pathlib import Path
from typing import Dict, List
from src.interfaces.base_loader import BaseLoader


class LoaderRegistry:
    """
    Maps file extensions (e.g. ".pdf") to BaseLoader instances.
    New formats are added by calling register() — no existing code changes.
    """

    def __init__(self):
        self._registry: Dict[str, BaseLoader] = {}

    def register(self, extension: str, loader: BaseLoader) -> None:
        """
        Register a loader for a given file extension.

        Args:
            extension: Lowercase file extension including dot, e.g. ".pdf"
            loader:    A BaseLoader instance to handle that extension.
        """
        self._registry[extension.lower()] = loader

    def load_directory(self, data_dir: Path) -> List[Dict]:
        """
        Walk a directory and load every file whose extension has a
        registered loader. Files with unknown extensions are skipped.

        Args:
            data_dir: Path to the folder containing documents.

        Returns:
            Flat list of page dicts from all documents combined.
        """
        all_pages: List[Dict] = []

        if not data_dir.exists():
            print(f"  [LoaderRegistry] Data directory not found: {data_dir}")
            return all_pages

        files = sorted(data_dir.iterdir())
        for file_path in files:
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            loader = self._registry.get(ext)
            if loader is None:
                print(f"  [LoaderRegistry] No loader for '{file_path.name}' — skipping.")
                continue
            print(f"  Loading '{file_path.name}'...")
            pages = loader.load(file_path)
            all_pages.extend(pages)
            print(f"    → {len(pages)} page(s) extracted.")

        return all_pages
