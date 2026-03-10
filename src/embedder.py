"""
embedder.py
-----------
Converts text chunks (and user queries) into dense vector representations
using a LOCAL sentence-transformers model — no API key, no cost, no internet
required after the first download.

Model choice: all-MiniLM-L6-v2
  - 384-dimensional output vectors
  - Downloads once (~80MB) and is cached on your machine forever after
  - Fast enough to embed hundreds of chunks in a few seconds on a laptop CPU
  - Strong semantic understanding for domain-specific text like medical policies
  - The SAME model is used for both document chunks AND user queries — this is
    mandatory so that both vectors live in the same vector space and cosine
    similarity scores are meaningful.

No batching complexity needed — sentence-transformers handles batching
internally and is optimised for CPU inference.
"""

from typing import List
from sentence_transformers import SentenceTransformer


class Embedder:
    """
    Wraps a local SentenceTransformer model and exposes two public methods:
      - embed_chunks(): embed a list of text strings (during ingestion)
      - embed_query(): embed a single query string (at retrieval time)
    """

    # ~80MB download on first use, then cached at ~/.cache/huggingface/
    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        """
        Load the model from local cache (or download it on first run).
        No API key required — runs entirely on your machine.
        """
        print(f"  Loading embedding model '{self.MODEL_NAME}' (downloads once if not cached)...")
        self.model = SentenceTransformer(self.MODEL_NAME)
        print(f"  Embedding model ready.")

    def embed_chunks(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of text chunks all at once.

        sentence-transformers handles batching internally so we just pass
        the full list — no manual batching needed.

        Args:
            texts: List of chunk text strings to embed.

        Returns:
            List of float vectors (384-dim each), one per input text,
            in the same order.
        """
        print(f"  Embedding {len(texts)} chunks locally (no API call)...")

        # encode() returns a numpy array; .tolist() converts to plain Python
        # floats which ChromaDB and the rest of the pipeline expect.
        vectors = self.model.encode(
            texts,
            show_progress_bar=True,   # shows a tqdm bar so you know it's working
            convert_to_numpy=True,
        ).tolist()

        return vectors

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single user query using the same model as embed_chunks().

        Args:
            query: The user's natural-language question.

        Returns:
            A single float vector of length 384.
        """
        vector = self.model.encode(
            [query],
            convert_to_numpy=True,
        ).tolist()[0]

        return vector