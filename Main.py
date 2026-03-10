"""
main.py
-------
Entry point for the Medical Office FAQ RAG Assistant.

Run with:
    python main.py

Optional flags:
    --reset     Wipe the existing vector store and re-ingest all documents.
                Use this after adding new files to the data/ folder.
    --data-dir  Path to the documents folder (default: ./data)
    --db-dir    Path to the ChromaDB storage folder (default: ./chroma_db)

Pipeline (first run):
    1. Load all .pdf / .docx / .txt files from data/
    2. Split pages into overlapping 500-char chunks
    3. Embed chunks with text-embedding-3-small
    4. Persist vectors + metadata to ChromaDB

Pipeline (subsequent runs):
    - Steps 1–4 are SKIPPED because ChromaDB already has the vectors on disk.
    - Jump straight to the interactive Q&A loop.

Q&A loop:
    - User types a question.
    - Retriever embeds the query, fetches top-10 candidates, MMR-ranks to top-5.
    - Generator passes context + question to GPT-4o-mini.
    - Answer + citations printed to terminal.
"""

import argparse
import os
import sys

from dotenv import load_dotenv 
load_dotenv()

from src.document_loader import DocumentLoader
from src.chunker import DocumentChunker
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import Generator


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
BANNER = """
╔══════════════════════════════════════════════════════════════╗
║       Greenfield Family Medical Clinic — FAQ Assistant       ║
║              Powered by RAG  |  CS325 Project 1B             ║
╚══════════════════════════════════════════════════════════════╝
Type your question and press Enter.
Commands:  'quit' or 'exit' to stop | 'reset' to rebuild the index
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Medical Office FAQ RAG Assistant"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Wipe and rebuild the vector store from scratch.",
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Folder containing source documents (default: ./data)",
    )
    parser.add_argument(
        "--db-dir",
        default="./chroma_db",
        help="ChromaDB persistence folder (default: ./chroma_db)",
    )
    return parser.parse_args()


def build_index(
    data_dir: str,
    embedder: Embedder,
    vector_store: VectorStore,
) -> None:
    """
    Run the full ingestion pipeline:
    Load → Chunk → Embed → Store.

    This is only called on the first run (or after --reset).
    """
    print("\n[1/4] Loading documents from:", data_dir)
    loader = DocumentLoader()
    pages = loader.load_from_folder(data_dir)

    if not pages:
        print("ERROR: No documents were loaded. Check the data/ folder.")
        sys.exit(1)

    print("\n[2/4] Chunking documents...")
    chunker = DocumentChunker(chunk_size=500, chunk_overlap=80)
    chunks = chunker.chunk_documents(pages)

    print(f"\n[3/4] Embedding {len(chunks)} chunks (this may take a minute)...")
    texts = [c["text"] for c in chunks]
    vectors = embedder.embed_chunks(texts)

    print("\n[4/4] Storing vectors in ChromaDB...")
    vector_store.add_chunks(chunks, vectors)

    print("\nIndex build complete.\n")


def qa_loop(retriever: Retriever, generator: Generator) -> None:
    """
    Interactive command-line Q&A loop.

    Each iteration:
      1. Read a question from stdin.
      2. Retrieve the most relevant chunks.
      3. Generate a grounded, cited answer.
      4. Print the answer.
    """
    print(BANNER)

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Graceful exit on Ctrl-C or pipe close
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        if query.lower() == "reset":
            print("Use --reset flag on startup to rebuild the index.")
            continue

        print("\nMedBot is thinking...\n")

        # --- Retrieval ---
        context_chunks = retriever.retrieve(query)

        # --- Generation ---
        answer = generator.generate(query, context_chunks)

        print("─" * 64)
        print("MedBot:", answer)
        print("─" * 64)

        # Show retrieved chunk metadata for transparency (debug-level info)
        if context_chunks:
            print(f"\n[Retrieved {len(context_chunks)} chunk(s) for context]")
            for i, chunk in enumerate(context_chunks, 1):
                score = chunk["similarity_score"]
                src   = chunk["source"]
                pg    = chunk["page"]
                print(f"  {i}. {src} (page {pg}) — similarity: {score:.3f}")
        print()


def main():
    args = parse_args()

    # ---------------------------------------------------------------------------
    # API Key — Groq only (embeddings run locally, no OpenAI key needed)
    # Get a free key at: https://console.groq.com
    # Never hard-code API keys in source code.
    # ---------------------------------------------------------------------------
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print(
            "ERROR: GROQ_API_KEY environment variable not set.\n"
            "  Get a free key at: https://console.groq.com\n"
            "  Linux/Mac:  export GROQ_API_KEY='gsk_...'\n"
            "  Windows:    set GROQ_API_KEY=gsk_...\n"
        )
        sys.exit(1)

    # ---------------------------------------------------------------------------
    # Initialise shared components
    # Embedder takes no API key — it runs the model locally on your machine.
    # Generator uses the Groq API key for LLM chat completions.
    # ---------------------------------------------------------------------------
    embedder     = Embedder()                                # local, no API key
    vector_store = VectorStore(persist_directory=args.db_dir)
    retriever    = Retriever(embedder=embedder, vector_store=vector_store)
    generator    = Generator(api_key=api_key)                # Groq API key

    # ---------------------------------------------------------------------------
    # Ingestion (first run or forced reset)
    # ---------------------------------------------------------------------------
    if args.reset:
        print("--reset flag detected. Wiping existing index...")
        vector_store.reset()

    if not vector_store.is_populated():
        print("Vector store is empty. Running ingestion pipeline...")
        build_index(
            data_dir=args.data_dir,
            embedder=embedder,
            vector_store=vector_store,
        )
    else:
        doc_count = vector_store.collection.count()
        print(f"Loaded existing index ({doc_count} chunks). Skipping ingestion.")

    # ---------------------------------------------------------------------------
    # Q&A Loop
    # ---------------------------------------------------------------------------
    qa_loop(retriever=retriever, generator=generator)


if __name__ == "__main__":
    main()