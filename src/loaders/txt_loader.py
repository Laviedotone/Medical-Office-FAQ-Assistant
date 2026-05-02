"""
src/loaders/txt_loader.py
--------------------------
Concrete loader for plain-text (.txt) files.

SRP: This class has one job — read a .txt file and return page dicts.
OCP: Implements BaseLoader so it plugs into LoaderRegistry without
     modifying any existing code.
"""

from pathlib import Path
from typing import List, Dict
from src.interfaces.base_loader import BaseLoader


class TXTLoader(BaseLoader):

    def load(self, file_path: Path) -> List[Dict]:
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        except Exception as e:
            print(f"  [TXTLoader] Could not read {file_path.name}: {e}")
            return []

        if not text:
            return []

        return [{
            "text": text,
            "source": file_path.name,
            "page": 1,
        }]
