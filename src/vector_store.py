"""
src/vector_store.py
--------------------
Concrete vector store backed by ChromaDB.

SOLID — Dependency Inversion Principle (DIP):
  Implements BaseVectorStore. Retriever depends on the abstraction,
  not on ChromaDB. Replace with FAISS/Pinecone by writing a new subclass.
"""

import uuid
from pathlib import Path
from typing import List, Dict

import chromadb
from src.interfaces.base_store import BaseVectorStore

COLLECTION_NAME = "medical_docs"


class ChromaVectorStore(BaseVectorStore):
    """
    Persists vectors and metadata to disk using ChromaDB.
    Uses cosine similarity for retrieval.
    """

    def __init__(self, db_dir: str = "./chroma_db"):
        Path(db_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=db_dir)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # BaseVectorStore interface implementation
    # ------------------------------------------------------------------

    def add(self, ids: List[str], embeddings: List[List[float]],
            texts: List[str], metadatas: List[Dict]) -> None:
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def query(self, query_embedding: List[float], n_results: int = 5) -> List[Dict]:
        count = self._collection.count()
        k = min(n_results, count)
        if k == 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        chunks: List[Dict] = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text": text,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", 0),
                "score": round(1 - dist, 4),  # cosine similarity
            })
        return chunks

    def is_populated(self) -> bool:
        return self._collection.count() > 0

    def reset(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print("  Vector store reset.")
