# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Medical Office FAQ RAG Assistant (Project 2)
# Optimized for minimal image size
# ─────────────────────────────────────────────────────────────────────────────
# Build:  docker build -t medical-faq-rag .
# Run:    docker run -it --env-file .env -v $(pwd)/chroma_db:/app/chroma_db medical-faq-rag
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

WORKDIR /app

# Install only what's absolutely needed at the OS level
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies directly — torch excluded to keep image small.
# sentence-transformers pulls a CPU-only minimal torch automatically.
RUN pip install --no-cache-dir \
    groq \
    sentence-transformers \
    chromadb \
    pdfplumber \
    python-docx \
    python-dotenv \
    pytest

# Copy application source
COPY src/    ./src/
COPY Main.py .
COPY data/   ./data/

# ChromaDB persistence directory
RUN mkdir -p /app/chroma_db

ENV PYTHONUNBUFFERED=1

CMD ["python", "Main.py"]