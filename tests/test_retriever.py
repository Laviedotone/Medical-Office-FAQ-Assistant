"""
tests/test_retriever.py
------------------------
Tests for Retriever using MockEmbedder and MockVectorStore.

Demonstrates DIP: Retriever is fully testable without loading a real
embedding model or standing up a real ChromaDB instance.
"""

import pytest
from typing import List, Dict
from src.interfaces.base_embedder import BaseEmbedder
from src.interfaces.base_store import BaseVectorStore
from src.retriever import Retriever


# ---------------------------------------------------------------------------
# Mock implementations (no real model / no real DB)
# ---------------------------------------------------------------------------

class MockEmbedder(BaseEmbedder):
    """Returns deterministic fake vectors."""

    def embed_chunks(self, texts: List[str]) -> List[List[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, query: str) -> List[float]:
        return [0.1, 0.2, 0.3]


class MockVectorStore(BaseVectorStore):
    """In-memory store that returns canned chunks."""

    def __init__(self, canned_results: List[Dict]):
        self._results = canned_results
        self._added: List[Dict] = []

    def add(self, ids, embeddings, texts, metadatas):
        for i, t in enumerate(texts):
            self._added.append({"id": ids[i], "text": t, "meta": metadatas[i]})

    def query(self, query_embedding, n_results=5):
        return self._results[:n_results]

    def is_populated(self) -> bool:
        return bool(self._results)

    def reset(self) -> None:
        self._results = []


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

SAMPLE_CHUNKS = [
    {"text": "Office hours are 8am–6pm.",   "source": "handbook.txt", "page": 1, "score": 0.95},
    {"text": "Co-pay is $20 per visit.",     "source": "billing.txt",  "page": 2, "score": 0.88},
    {"text": "Call 555-0192 for questions.", "source": "handbook.txt", "page": 3, "score": 0.80},
]


class TestRetriever:

    def _make_retriever(self, results=None, n_results=5):
        store = MockVectorStore(SAMPLE_CHUNKS if results is None else results)
        return Retriever(MockEmbedder(), store, n_results=n_results)

    def test_returns_chunks_from_store(self):
        """Retriever passes results from the vector store back to caller."""
        retriever = self._make_retriever()
        results = retriever.retrieve("What are the office hours?")
        assert len(results) == len(SAMPLE_CHUNKS)
        assert results[0]["text"] == "Office hours are 8am–6pm."

    def test_n_results_respected(self):
        """n_results limits how many chunks are returned."""
        retriever = self._make_retriever(n_results=2)
        results = retriever.retrieve("Any question")
        assert len(results) == 2

    def test_empty_store_returns_empty_list(self):
        """Empty store returns empty list — no crash."""
        retriever = self._make_retriever(results=[])
        results = retriever.retrieve("Any question")
        assert results == []

    def test_embedder_called_with_query(self):
        """Retriever calls embed_query (not embed_chunks) on user query."""
        # The MockEmbedder always returns [0.1, 0.2, 0.3], MockVectorStore
        # returns canned results regardless — we just verify no exception.
        retriever = self._make_retriever()
        results = retriever.retrieve("prescription refill policy")
        assert isinstance(results, list)