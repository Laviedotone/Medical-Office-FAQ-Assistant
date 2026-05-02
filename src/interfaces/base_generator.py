"""
src/interfaces/base_generator.py
----------------------------------
Abstract base class for all LLM generation implementations.

SOLID Principle Applied: Dependency Inversion Principle (DIP)
  - The QA loop depends on this abstraction, not on GroqGenerator.
  - Enables MockGenerator in tests (no real API calls).
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional


class BaseGenerator(ABC):

    @abstractmethod
    def generate(self, query: str, context_chunks: Optional[List[Dict]]) -> str:
        """
        Generate a grounded answer from query + retrieved context.

        Args:
            query:          The user's natural-language question.
            context_chunks: Retrieved chunk dicts, or None if nothing found.

        Returns:
            A string containing the answer and source citations.
        """
        pass
