"""
src/chunker.py
---------------
Splits raw page text into overlapping chunks suitable for embedding.

SOLID — Single Responsibility Principle (SRP):
  This class has ONE job: take page dicts and return chunk dicts.
  It knows nothing about loading, embedding, or retrieval.
"""

from typing import List, Dict


class DocumentChunker:
    """
    Splits page text into overlapping fixed-size chunks.

    Args:
        chunk_size:    Maximum characters per chunk.
        chunk_overlap: Characters of overlap between consecutive chunks
                       so that context is not lost at boundaries.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, pages: List[Dict]) -> List[Dict]:
        """
        Split a list of page dicts into a flat list of chunk dicts.

        Each chunk dict carries:
            text   — the chunk text
            source — original filename (for citations)
            page   — page number (for citations)
            chunk  — chunk index within that page (for unique IDs)

        Args:
            pages: Output from a loader — list of page dicts.

        Returns:
            Flat list of chunk dicts ready for embedding.
        """
        chunks: List[Dict] = []

        for page in pages:
            text = page["text"]
            source = page["source"]
            page_num = page["page"]

            # Slide a window of chunk_size with chunk_overlap step
            start = 0
            chunk_idx = 0
            while start < len(text):
                end = start + self.chunk_size
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append({
                        "text": chunk_text,
                        "source": source,
                        "page": page_num,
                        "chunk": chunk_idx,
                    })
                    chunk_idx += 1
                start += self.chunk_size - self.chunk_overlap

        return chunks
