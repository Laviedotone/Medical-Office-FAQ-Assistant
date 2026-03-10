"""
vector_store.py
---------------
Manages persistence of chunk embeddings in ChromaDB — a lightweight,
file-backed vector database that requires zero infrastructure setup.

Why ChromaDB?
  - Runs entirely on local disk; no API keys or cloud services needed
  - Python-native interface integrates cleanly with the rest of the pipeline
  - Supports metadata filtering (so we can search only within a specific
    document if needed in future extensions)
  - Uses HNSW (Hierarchical Navigable Small World) indexing internally,
    giving O(log n) approximate nearest-neighbor search

Schema (per stored item):
  - id:        chunk_id string (unique)
  - embedding: 1536-dim float vector
  - document:  chunk text (stored as ChromaDB "document")
  - metadata:  { source: str, page: int, chunk_id: str }

The "document" field is the text payload we'll hand to the LLM later.
The metadata fields are what we surface in citations.
"""

from typing import List, Dict, Tuple
import chromadb
""" Delete this: (from chromadb.config import Settings) Not used anywhere in the code"""


class VectorStore:
    """
    Thin wrapper around a ChromaDB collection.

    Responsibilities:
      1. Persist chunk vectors + text + metadata to disk on first run.
      2. At query time, return the k most similar chunks (text + metadata).
      3. Expose a flag so main.py can skip re-ingestion if the index
         already exists from a previous run.
    """

    COLLECTION_NAME = "medical_faq"

    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Args:
            persist_directory: Folder where ChromaDB stores its files.
                               Will be created automatically on first use.
        """
        self.persist_directory = persist_directory

        # PersistentClient stores the database on disk between runs so we
        # don't have to re-embed all documents every time the app starts.
        self.client = chromadb.PersistentClient(path=persist_directory)

        # get_or_create_collection is idempotent — safe to call every startup.
        # cosine distance is the right metric for comparing text embeddings:
        # it measures the angle between vectors, which reflects semantic similarity
        # regardless of vector magnitude.
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def is_populated(self) -> bool:
        """
        Check whether the collection already contains vectors from a previous run.
        Used by main.py to decide whether to re-run ingestion or skip it.
        """
        return self.collection.count() > 0

    def add_chunks(self, chunks: List[Dict], embeddings: List[List[float]]) -> None:
        """
        Store chunks and their vectors in the ChromaDB collection.

        Args:
            chunks:     List of chunk dicts (text, source, page, chunk_id).
            embeddings: Parallel list of float vectors from the Embedder.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) must match embedding count ({len(embeddings)})"
            )

        ids         = [c["chunk_id"] for c in chunks]
        documents   = [c["text"]     for c in chunks]
        metadatas   = [
            {"source": c["source"], "page": c["page"], "chunk_id": c["chunk_id"]}
            for c in chunks
        ]

        # ChromaDB accepts batch upserts; upsert is safe to call even if some
        # IDs already exist (useful if you add new documents later without
        # wiping the whole DB).
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        print(f"Stored {len(chunks)} chunks in ChromaDB at '{self.persist_directory}'")

    def similarity_search(
        self, query_vector: List[float], k: int = 5
    ) -> List[Dict]:
        """
        Find the k chunks whose embeddings are nearest to the query vector.

        ChromaDB returns results sorted by ascending distance (closest first).
        We convert distance to a similarity score (1 - distance) so callers
        get an intuitive 0–1 score where 1.0 = perfect match.

        Args:
            query_vector: Embedding of the user's query.
            k:            Number of results to return (default 5).

        Returns:
            List of result dicts, each containing:
              { text, source, page, chunk_id, similarity_score }
        """
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, self.collection.count()),  # can't ask for more than we have
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance ∈ [0, 2]; convert to similarity ∈ [-1, 1]
            # For well-formed text embeddings, similarity is typically 0–1.
            similarity = 1.0 - dist

            hits.append({
                "text":             doc,
                "source":           meta["source"],
                "page":             meta["page"],
                "chunk_id":         meta["chunk_id"],
                "similarity_score": round(similarity, 4),
            })

        return hits

    def reset(self) -> None:
        """
        Delete all stored chunks (useful for testing or rebuilding the index).
        After calling this, is_populated() will return False.
        """
        self.client.delete_collection(self.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print("Vector store reset — all chunks deleted.")