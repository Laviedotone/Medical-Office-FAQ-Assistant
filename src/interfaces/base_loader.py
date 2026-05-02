"""
src/interfaces/base_loader.py
------------------------------
Abstract base class for all document loader implementations.

SOLID Principle Applied: Open/Closed Principle (OCP)
  - The system is OPEN for extension: add a new file type by writing
    a new class that extends BaseLoader and registering it.
  - The system is CLOSED for modification: LoaderRegistry and the rest
    of the pipeline never change when a new format is added.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict


class BaseLoader(ABC):
    """
    Contract that every document loader must fulfill.
    """

    @abstractmethod
    def load(self, file_path: Path) -> List[Dict]:
        """
        Load a single file and extract its text content page by page.

        Args:
            file_path: Path object pointing to the file to load.

        Returns:
            List of page dicts: [{"text": str, "source": str, "page": int}]
            Returns an empty list if the file has no extractable text.
        """
        pass
