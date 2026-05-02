"""
src/embedder.py
----------------
Concrete embedder using a local sentence-transformers model.

SOLID — Dependency Inversion Principle (DIP):
  Implements BaseEmbedder so Retriever depends on the abstraction,
  not on this specific model. Swap models by writing another subclass.

Model: all-MiniLM-L6-v2
  - 384-dimensional vectors
  - ~80MB, downloaded once and cached at ~/.cache/huggingface/
  - No API key required — runs entirely on-machine
"""

from typing import List
from src.interfaces.base_embedder import BaseEmbedder

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False


class SentenceEmbedder(BaseEmbedder):
    """Wraps sentence-transformers for chunk and query embedding."""

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        if not _ST_AVAILABLE:
            raise ImportError("sentence-transformers is required. "
                              "Run: pip install sentence-transformers")
        print(f"  Loading embedding model '{self.MODEL_NAME}'...")
        self.model = SentenceTransformer(self.MODEL_NAME)
        print("  Embedding model ready.")

    def embed_chunks(self, texts: List[str]) -> List[List[float]]:
        print(f"  Embedding {len(texts)} chunks (local, no API)...")
        return self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).tolist()

    def embed_query(self, query: str) -> List[float]:
        return self.model.encode(
            [query],
            convert_to_numpy=True,
        ).tolist()[0]
