"""
src/interfaces/base_embedder.py
---------------------------------
Abstract base class for all embedding implementations.

SOLID Principle Applied: Dependency Inversion Principle (DIP)
  - The Retriever (high-level module) depends on THIS abstraction,
    not on the concrete SentenceEmbedder.
  - Swapping models (sentence-transformers → OpenAI) requires only a
    new subclass — Retriever code stays untouched.
  - Enables MockEmbedder in tests (no real model needed).
"""

from abc import ABC, abstractmethod
from typing import List


class BaseEmbedder(ABC):

    @abstractmethod
    def embed_chunks(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of text strings into float vectors."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string into a float vector."""
        pass
