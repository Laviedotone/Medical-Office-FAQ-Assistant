"""
src/interfaces/base_store.py
------------------------------
Abstract base class for all vector store implementations.

SOLID Principle Applied: Dependency Inversion Principle (DIP)
  - Retriever depends on this abstraction, not on ChromaDB directly.
  - Swapping ChromaDB for FAISS or Pinecone requires only a new subclass.
"""

from abc import ABC, abstractmethod
from typing import List, Dict


class BaseVectorStore(ABC):

    @abstractmethod
    def add(self, ids: List[str], embeddings: List[List[float]],
            texts: List[str], metadatas: List[Dict]) -> None:
        """Persist a batch of chunks with their embeddings and metadata."""
        pass

    @abstractmethod
    def query(self, query_embedding: List[float], n_results: int) -> List[Dict]:
        """Return the n most similar chunks to the query embedding."""
        pass

    @abstractmethod
    def is_populated(self) -> bool:
        """Return True if the store already contains indexed documents."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Delete all stored vectors and metadata."""
        pass
