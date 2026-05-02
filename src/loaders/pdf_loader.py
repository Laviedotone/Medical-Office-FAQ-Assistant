"""
src/loaders/pdf_loader.py
--------------------------
Concrete loader for PDF files using pdfplumber.

SRP: One job — extract text and tables from a PDF.
OCP: Implements BaseLoader; registered in LoaderRegistry without
     modifying any existing pipeline code.
"""

from pathlib import Path
from typing import List, Dict
from src.interfaces.base_loader import BaseLoader

try:
    import pdfplumber
    _PDFPLUMBER_AVAILABLE = True
except ImportError:
    _PDFPLUMBER_AVAILABLE = False


class PDFLoader(BaseLoader):

    def load(self, file_path: Path) -> List[Dict]:
        if not _PDFPLUMBER_AVAILABLE:
            print("  [PDFLoader] pdfplumber not installed. Skipping PDF.")
            return []

        pages: List[Dict] = []
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    # Convert tables to markdown first so they're searchable
                    table_text = ""
                    tables = page.extract_tables()
                    for table in tables:
                        if table:
                            rows = [" | ".join(str(c) if c else "" for c in row)
                                    for row in table]
                            table_text += "\n" + "\n".join(rows) + "\n"

                    raw_text = page.extract_text() or ""
                    combined = (table_text + "\n" + raw_text).strip()

                    if combined:
                        pages.append({
                            "text": combined,
                            "source": file_path.name,
                            "page": page_num,
                        })
        except Exception as e:
            print(f"  [PDFLoader] Error reading {file_path.name}: {e}")

        return pages
