"""
chunker.py
----------
Splits raw page-level documents into smaller, overlapping text chunks
suitable for embedding and vector storage.

Design decisions:
  - We use LangChain's RecursiveCharacterTextSplitter, which tries to split
    on paragraph breaks (\n\n) first, then newlines, then spaces, then
    characters.  This preserves semantic boundaries better than splitting
    by a fixed character count alone.
  - Chunk size: 500 characters (~100–120 words) — large enough to contain
    a complete policy statement, small enough for precise retrieval.
  - Overlap: 80 characters — catches sentences that span a chunk boundary,
    preventing an answer from being cut in half.
  - Each output chunk inherits the source/page metadata from its parent
    document page so citations remain accurate after chunking.
"""

from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    """
    Converts a list of page-level document dicts into a larger list of
    smaller, overlapping chunk dicts.

    Each chunk dict has the shape:
        {
            "text"   : str,   # the chunk's text content
            "source" : str,   # original filename (e.g. "patient_handbook.txt")
            "page"   : int,   # page number within that file
            "chunk_id": str   # unique identifier "<source>_p<page>_c<n>"
        }
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80):
        """
        Args:
            chunk_size:    Target character count per chunk. 500 chars ≈ 100 words.
                           Keeps chunks small for precise embedding without losing
                           full policy sentences.
            chunk_overlap: Characters shared between consecutive chunks.
                           80-char overlap ensures a sentence near a boundary
                           appears in at least one complete chunk.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # RecursiveCharacterTextSplitter tries each separator in order,
        # falling back to the next if a split would exceed chunk_size.
        # This means we respect paragraph structure first, then sentences.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def chunk_documents(self, pages: List[Dict]) -> List[Dict]:
        """
        Split each page-level document into overlapping chunks.

        Args:
            pages: Output from DocumentLoader.load_from_folder() —
                   a list of {"text", "source", "page"} dicts.

        Returns:
            A flat list of chunk dicts, each with a unique chunk_id.
        """
        all_chunks: List[Dict] = []

        for page in pages:
            raw_text = page["text"]
            source   = page["source"]
            page_num = page["page"]

            # Split the page text into sub-chunks
            sub_texts = self.splitter.split_text(raw_text)

            for chunk_index, chunk_text in enumerate(sub_texts):
                chunk_text = chunk_text.strip()
                if not chunk_text:
                    continue  # skip empty chunks that can arise from whitespace

                # Unique ID encodes file, page, and position within page
                # so we can trace any chunk back to its exact origin.
                chunk_id = f"{source}_p{page_num}_c{chunk_index}"

                all_chunks.append({
                    "text":     chunk_text,
                    "source":   source,
                    "page":     page_num,
                    "chunk_id": chunk_id,
                })

        print(f"Chunking complete: {len(pages)} page(s) → {len(all_chunks)} chunk(s)")
        return all_chunks