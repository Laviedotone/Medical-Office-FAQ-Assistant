"""
src/loaders/docx_loader.py
---------------------------
Concrete loader for Word (.docx) files.

SRP: One job — extract text from a .docx file.
OCP: Implements BaseLoader; registered in LoaderRegistry without
     modifying any existing pipeline code.
"""

from pathlib import Path
from typing import List, Dict
from src.interfaces.base_loader import BaseLoader

try:
    from docx import Document
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False


class DOCXLoader(BaseLoader):

    def load(self, file_path: Path) -> List[Dict]:
        if not _DOCX_AVAILABLE:
            print("  [DOCXLoader] python-docx not installed. Skipping DOCX.")
            return []

        try:
            doc = Document(str(file_path))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as e:
            print(f"  [DOCXLoader] Error reading {file_path.name}: {e}")
            return []

        if not text.strip():
            return []

        # Word docs don't expose programmatic page breaks, treat as page 1
        return [{
            "text": text.strip(),
            "source": file_path.name,
            "page": 1,
        }]
