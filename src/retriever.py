"""
retriever.py
------------
Sits between the VectorStore and the Generator.
Given a user query, it:
  1. Embeds the query (via Embedder)
  2. Pulls the top-K candidate chunks from VectorStore
  3. Applies a similarity threshold to filter low-confidence results
  4. Re-ranks with Maximal Marginal Relevance (MMR) to avoid returning
     five chunks that are nearly identical to each other

Why MMR?
  Cosine similarity alone tends to surface the top-K most similar chunks,
  which often turn out to be consecutive paragraphs from the same section —
  redundant information.  MMR balances relevance against diversity by
  iteratively selecting the chunk that is relevant to the query AND
  maximally different from already-selected chunks.
  Result: broader coverage when a question touches multiple policy areas.

Similarity Threshold:
  If the best-matching chunk scores below MIN_SIMILARITY (0.25), the
  documents probably don't contain an answer and we tell the user so,
  rather than hallucinating or returning irrelevant content.
  (0.25 is appropriate for cosine similarity with text-embedding-3-small;
  tune this value during testing if needed.)
"""

import math
from typing import List, Dict, Optional
from src.embedder import Embedder
from src.vector_store import VectorStore


class Retriever:
    """
    Orchestrates query embedding → similarity search → MMR re-ranking.
    """

    # Chunks with similarity below this threshold are considered irrelevant.
    MIN_SIMILARITY = 0.25

    # We fetch a larger candidate pool first, then MMR trims it down to FINAL_K.
    CANDIDATE_K = 10
    FINAL_K = 5

    # MMR lambda: 1.0 = pure relevance (no diversity), 0.0 = pure diversity.
    # 0.6 gives a good balance — slightly biased toward relevance.
    MMR_LAMBDA = 0.6

    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query: str) -> Optional[List[Dict]]:
        """
        Full retrieval pipeline for one user query.

        Args:
            query: The user's natural-language question.

        Returns:
            A list of up to FINAL_K chunk dicts (text, source, page, score),
            or None if no chunk clears the similarity threshold.
        """
        # Step 1 — embed the query in the same vector space as the documents
        query_vector = self.embedder.embed_query(query)

        # Step 2 — pull a larger candidate set so MMR has options to choose from
        candidates = self.vector_store.similarity_search(
            query_vector=query_vector,
            k=self.CANDIDATE_K,
        )

        if not candidates:
            return None

        # Step 3 — gate on similarity threshold
        # If even the best match is below the threshold, we have no useful answer.
        best_score = candidates[0]["similarity_score"]
        if best_score < self.MIN_SIMILARITY:
            return None

        # Step 4 — MMR re-ranking on the candidate set
        selected = self._mmr_rerank(query_vector, candidates)

        return selected

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _mmr_rerank(
        self, query_vector: List[float], candidates: List[Dict]
    ) -> List[Dict]:
        """
        Maximal Marginal Relevance selection.

        At each step we choose the candidate that maximises:
            MMR_LAMBDA * sim(chunk, query)
            - (1 - MMR_LAMBDA) * max(sim(chunk, already_selected))

        This iteratively adds chunks that are both relevant AND diverse.

        Args:
            query_vector: The embedded query.
            candidates:   Candidate chunks from similarity_search, ordered by score.

        Returns:
            Up to FINAL_K chunks after MMR selection.
        """
        # Extract the text vectors from metadata — we need them for pairwise
        # similarity inside MMR.  Since ChromaDB does not return vectors by default
        # in the query results, we approximate chunk-to-chunk similarity using the
        # precomputed similarity scores: we treat sim(chunk_i, chunk_j) as
        # min(score_i, score_j) / max(score_i, score_j).  This is a heuristic that
        # works well in practice for filtering near-duplicate paragraphs.

        selected: List[Dict] = []
        remaining = list(candidates)  # candidates we haven't selected yet

        while remaining and len(selected) < self.FINAL_K:
            best_chunk = None
            best_mmr_score = -float("inf")

            for chunk in remaining:
                # Relevance term: similarity to the query
                relevance = chunk["similarity_score"]

                # Diversity term: max similarity to already-selected chunks
                # (we want to PENALISE chunks that are close to what we already have)
                if not selected:
                    redundancy = 0.0
                else:
                    # Approximate pairwise similarity with a ratio of scores
                    redundancy = max(
                        self._approx_similarity(chunk, sel) for sel in selected
                    )

                mmr_score = (
                    self.MMR_LAMBDA * relevance
                    - (1 - self.MMR_LAMBDA) * redundancy
                )

                if mmr_score > best_mmr_score:
                    best_mmr_score = mmr_score
                    best_chunk = chunk

            if best_chunk is not None:
                selected.append(best_chunk)
                remaining.remove(best_chunk)

        return selected

    def _approx_similarity(self, chunk_a: Dict, chunk_b: Dict) -> float:
        """
        Approximate the similarity between two chunks using their individual
        query-similarity scores as a proxy.

        Rationale: two chunks with very similar scores likely discuss the same
        topic at the same depth — a reasonable redundancy signal.
        If one chunk scores 0.9 and the other 0.88, they're probably adjacent
        paragraphs; if one scores 0.9 and the other 0.4, they cover
        different topics.
        """
        a = chunk_a["similarity_score"]
        b = chunk_b["similarity_score"]
        if max(a, b) == 0:
            return 0.0
        return min(a, b) / max(a, b)