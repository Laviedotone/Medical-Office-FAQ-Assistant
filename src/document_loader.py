"""
document_loader.py
------------------
Handles loading and text extraction from multiple file formats:
  - PDF (.pdf): uses pdfplumber for layout-aware extraction + table handling
  - Word (.docx): uses python-docx for paragraph extraction
  - Plain text (.txt): standard file I/O

Every document chunk produced here carries metadata (source filename, page number)
so the retriever can cite exactly where an answer came from later in the pipeline.
"""

import os
from pathlib import Path
from typing import List, Dict

import pdfplumber
from docx import Document as DocxDocument


class DocumentLoader:
    """
    Loads all supported documents from a folder and returns a flat list of
    page-level document dictionaries.  Each dict has the shape:
        { "text": str, "source": str, "page": int }
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

    def load_from_folder(self, folder_path: str) -> List[Dict]:
        """
        Iterate over every file in `folder_path`, detect its type, and
        route it to the appropriate parser.  Unsupported formats are skipped
        with a warning so the pipeline never crashes on stray files.

        Args:
            folder_path: Path to the directory containing source documents.

        Returns:
            List of page dicts: [{"text": ..., "source": ..., "page": ...}, ...]
        """
        all_docs: List[Dict] = []
        data_path = Path(folder_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Data folder not found: {folder_path}")

        for file_path in sorted(data_path.iterdir()):
            ext = file_path.suffix.lower()

            if ext not in self.SUPPORTED_EXTENSIONS:
                print(f"  [SKIP] Unsupported file type: {file_path.name}")
                continue

            print(f"  [LOAD] {file_path.name}")
            try:
                if ext == ".pdf":
                    pages = self._load_pdf(file_path)
                elif ext == ".docx":
                    pages = self._load_docx(file_path)
                else:  # .txt
                    pages = self._load_txt(file_path)

                all_docs.extend(pages)
                print(f"         -> {len(pages)} page(s) extracted")

            except Exception as exc:
                # Log the error but keep going so one bad file doesn't halt ingestion
                print(f"  [ERROR] Could not load {file_path.name}: {exc}")

        print(f"\nTotal pages/sections loaded: {len(all_docs)}")
        return all_docs

    # ------------------------------------------------------------------
    # Private parsers
    # ------------------------------------------------------------------

    def _load_pdf(self, file_path: Path) -> List[Dict]:
        """
        Extract text from every page of a PDF.

        Strategy:
          1. Extract raw page text via pdfplumber (preserves layout better than PyPDF2).
          2. Detect tables on each page and prepend them as markdown so structured
             data (fee schedules, insurance tables) is searchable as text.
          3. Store source filename + 1-based page number in metadata.
        """
        pages: List[Dict] = []

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""

                # Convert any tables found on this page to markdown and
                # prepend them to the page text so they are included in chunks
                tables = page.extract_tables()
                markdown_tables = ""
                for table in tables:
                    if table:
                        markdown_tables += self._table_to_markdown(table) + "\n\n"

                full_text = (markdown_tables + text).strip()

                if full_text:
                    pages.append({
                        "text": full_text,
                        "source": file_path.name,
                        "page": page_num
                    })

        return pages

    def _load_docx(self, file_path: Path) -> List[Dict]:
        """
        Extract paragraph text from a Word document.
        All paragraphs are joined into a single "page" because .docx files
        do not have a natural page-break concept accessible via python-docx.
        The whole document counts as page 1.
        """
        doc = DocxDocument(str(file_path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs)

        if full_text:
            return [{"text": full_text, "source": file_path.name, "page": 1}]
        return []

    def _load_txt(self, file_path: Path) -> List[Dict]:
        """
        Read a plain-text file and treat it as a single page.
        UTF-8 is assumed; falls back to latin-1 for legacy encodings.
        """
        try:
            content = file_path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="latin-1").strip()

        if content:
            return [{"text": content, "source": file_path.name, "page": 1}]
        return []

    def _table_to_markdown(self, table: List[List]) -> str:
        """
        Convert a pdfplumber table (a list of row-lists) into a GitHub-flavored
        markdown table.  None cells are replaced with empty strings so the
        markdown does not break.

        Example pdfplumber output:
            [["Plan", "Co-pay"], ["HMO", "$20"], ["PPO", "$30"]]
        Becomes:
            | Plan | Co-pay |
            | --- | --- |
            | HMO | $20 |
            | PPO | $30 |
        """
        if not table:
            return ""

        def cell(v):
            return str(v).replace("\n", " ") if v is not None else ""

        header = table[0]
        rows = table[1:]

        md = "| " + " | ".join(cell(h) for h in header) + " |\n"
        md += "| " + " | ".join("---" for _ in header) + " |\n"
        for row in rows:
            md += "| " + " | ".join(cell(c) for c in row) + " |\n"

        return md