"""
Main.py
--------
Entry point for the Medical Office FAQ RAG Assistant (Project 2).

This file is the Composition Root — the ONLY place where concrete classes
are instantiated. High-level modules (Retriever, qa_loop) never import
concrete classes directly; they receive them as injected dependencies.

Run:
    python Main.py
    python Main.py --reset
    python Main.py --data-dir ./data --db-dir ./chroma_db
"""

import argparse
import os
import uuid
from pathlib import Path
from typing import List, Dict

from dotenv import load_dotenv
load_dotenv()

# ── Loader system (OCP) ──────────────────────────────────────────────────────
from src.loaders.loader_registry import LoaderRegistry
from src.loaders.pdf_loader      import PDFLoader
from src.loaders.docx_loader     import DOCXLoader
from src.loaders.txt_loader      import TXTLoader

# ── Pipeline components ──────────────────────────────────────────────────────
from src.chunker      import DocumentChunker
from src.embedder     import SentenceEmbedder
from src.vector_store import ChromaVectorStore
from src.retriever    import Retriever
from src.generator    import GroqGenerator

# ── Abstraction (type hint for qa_loop) ─────────────────────────────────────
from src.interfaces.base_generator import BaseGenerator

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║       Greenfield Family Medical Clinic — FAQ Assistant       ║
║               CS325 Project 2  |  Spring 2026                ║
╚══════════════════════════════════════════════════════════════╝
Type your question and press Enter.
Commands:  'quit' or 'exit' to stop
"""


# ---------------------------------------------------------------------------
# Ingestion pipeline
# ---------------------------------------------------------------------------

def build_index(data_dir: Path,
                registry: LoaderRegistry,
                chunker: DocumentChunker,
                embedder: SentenceEmbedder,
                vector_store: ChromaVectorStore) -> None:
    """Load documents → chunk → embed → store."""
    print("\n[1/3] Loading documents...")
    pages = registry.load_directory(data_dir)
    if not pages:
        print("  No documents found. Add .txt / .pdf / .docx files to ./data/")
        return

    print(f"\n[2/3] Chunking {len(pages)} page(s)...")
    chunks: List[Dict] = chunker.chunk(pages)
    print(f"  → {len(chunks)} chunks created.")

    print("\n[3/3] Embedding and storing chunks...")
    texts     = [c["text"]   for c in chunks]
    metadatas = [{"source": c["source"], "page": c["page"]} for c in chunks]
    ids       = [str(uuid.uuid4()) for _ in chunks]
    embeddings = embedder.embed_chunks(texts)
    vector_store.add(ids=ids, embeddings=embeddings,
                     texts=texts, metadatas=metadatas)
    print(f"  → {len(chunks)} chunks stored in vector DB.\n")


# ---------------------------------------------------------------------------
# QA loop — depends only on abstractions
# ---------------------------------------------------------------------------

def qa_loop(retriever: Retriever, generator: BaseGenerator) -> None:
    print(BANNER)
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        chunks = retriever.retrieve(query)
        answer = generator.generate(query, chunks)
        print(f"\nMedBot: {answer}\n")


# ---------------------------------------------------------------------------
# Entry point — Composition Root
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Medical Office FAQ RAG Assistant")
    p.add_argument("--reset",    action="store_true",
                   help="Wipe and rebuild the vector index.")
    p.add_argument("--data-dir", default="./data",
                   help="Folder containing clinic documents.")
    p.add_argument("--db-dir",   default="./chroma_db",
                   help="Folder for ChromaDB persistence.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Wire the loader registry (OCP) ──────────────────────────────────────
    registry = LoaderRegistry()
    registry.register(".txt",  TXTLoader())
    registry.register(".pdf",  PDFLoader())
    registry.register(".docx", DOCXLoader())

    # ── Instantiate pipeline components ─────────────────────────────────────
    chunker      = DocumentChunker(chunk_size=800, chunk_overlap=150)
    embedder     = SentenceEmbedder()
    vector_store = ChromaVectorStore(db_dir=args.db_dir)
    retriever    = Retriever(embedder=embedder,
                             vector_store=vector_store,
                             n_results=5)
    generator    = GroqGenerator()

    # ── Optionally reset index ───────────────────────────────────────────────
    if args.reset:
        print("Resetting vector store...")
        vector_store.reset()

    # ── Build index if empty ─────────────────────────────────────────────────
    if not vector_store.is_populated():
        print("Vector store empty — running ingestion pipeline...")
        build_index(
            data_dir=Path(args.data_dir),
            registry=registry,
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
        )
    else:
        print(f"Existing index found. Skipping ingestion. "
              f"(Use --reset to rebuild)")

    # ── Start QA loop ────────────────────────────────────────────────────────
    qa_loop(retriever=retriever, generator=generator)


if __name__ == "__main__":
    main()
