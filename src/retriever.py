"""
src/retriever.py
-----------------
Orchestrates embedding a query and fetching the top-k similar chunks.

SOLID — Dependency Inversion Principle (DIP):
  Retriever depends on BaseEmbedder and BaseVectorStore — NOT on any
  concrete class. Concrete implementations are injected at runtime
  from Main.py (Composition Root pattern).
"""

from typing import List, Dict
from src.interfaces.base_embedder import BaseEmbedder
from src.interfaces.base_store import BaseVectorStore


class Retriever:
    """
    Converts a user query to a vector and retrieves the most relevant chunks.

    Args:
        embedder:     Any BaseEmbedder implementation.
        vector_store: Any BaseVectorStore implementation.
        n_results:    Number of top chunks to return per query.
    """

    def __init__(self, embedder: BaseEmbedder,
                 vector_store: BaseVectorStore,
                 n_results: int = 5):
        self._embedder = embedder
        self._store = vector_store
        self._n_results = n_results

    def retrieve(self, query: str) -> List[Dict]:
        """
        Embed the query and return the top-k matching chunks.

        Args:
            query: Natural-language user question.

        Returns:
            List of chunk dicts sorted by relevance (most relevant first).
        """
        query_vector = self._embedder.embed_query(query)
        return self._store.query(query_vector, n_results=self._n_results)
