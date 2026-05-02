# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Medical Office FAQ RAG Assistant (Project 2)
# ─────────────────────────────────────────────────────────────────────────────
# Build:  docker build -t medical-faq-rag .
# Run:    docker run -it --env-file .env -v $(pwd)/chroma_db:/app/chroma_db medical-faq-rag
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Install system dependencies needed by some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY src/       ./src/
COPY Main.py    .
COPY data/      ./data/

# ChromaDB persistence directory (mount a volume here to persist between runs)
RUN mkdir -p /app/chroma_db

# Environment variables (override with --env-file .env at runtime)
ENV PYTHONUNBUFFERED=1

# Default command — runs the interactive QA assistant
CMD ["python", "Main.py"]
