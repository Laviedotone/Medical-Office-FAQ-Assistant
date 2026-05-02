# 🏥 Medical Office FAQ RAG Assistant — Project 2
### CS325 · Spring 2026 · Refactored with SOLID, Tests, Docker, and CI

A Retrieval-Augmented Generation (RAG) chatbot for **Greenfield Family Medical Clinic**. Patients and staff ask natural-language questions; the assistant retrieves the most relevant passages from clinic documents and generates a grounded, source-cited answer using the Groq LLM API.

---

## What the Project Does

1. **Ingests** `.txt`, `.pdf`, and `.docx` clinic documents from `./data/`
2. **Chunks** each document into overlapping text segments
3. **Embeds** chunks locally using `sentence-transformers` (no API key needed)
4. **Stores** vectors in ChromaDB (persisted to `./chroma_db/`)
5. **Answers** questions at runtime by retrieving top-5 chunks → Groq LLM → cited answer

---

## Project Structure

```
Medical-Office-FAQ-Assistant/
│
├── Main.py                        # Entry point & Composition Root
├── requirements.txt
├── Dockerfile
├── .env.example                   # Copy to .env and fill in GROQ_API_KEY
├── .gitignore
├── README.md
├── REFACTORING.md
│
├── data/                          # Clinic documents (txt / pdf / docx)
│   ├── patient_handbook.txt
│   ├── hipaa_privacy_notice.txt
│   ├── insurance_billing_faq.txt
│   ├── prescription_medication_policy.txt
│   └── preventive_care_guidelines.txt
│
├── src/
│   ├── __init__.py
│   ├── chunker.py                 # DocumentChunker (SRP)
│   ├── embedder.py                # SentenceEmbedder (DIP — implements BaseEmbedder)
│   ├── vector_store.py            # ChromaVectorStore (DIP — implements BaseVectorStore)
│   ├── retriever.py               # Retriever (depends on abstractions only)
│   ├── generator.py               # GroqGenerator (DIP — implements BaseGenerator)
│   │
│   ├── interfaces/                # Abstract base classes (DIP contracts)
│   │   ├── __init__.py
│   │   ├── base_loader.py
│   │   ├── base_embedder.py
│   │   ├── base_store.py
│   │   └── base_generator.py
│   │
│   └── loaders/                   # OCP — one class per file format
│       ├── __init__.py
│       ├── loader_registry.py     # Maps extensions → loaders
│       ├── txt_loader.py
│       ├── pdf_loader.py
│       └── docx_loader.py
│
├── tests/
│   ├── __init__.py
│   ├── test_loader_registry.py
│   ├── test_chunker.py
│   ├── test_retriever.py
│   ├── test_generator.py
│   └── test_loaders.py
│
├── class_diagram.png              # UML Class Diagram
├── sequence_diagram.png           # UML Sequence Diagram
│
└── .github/
    └── workflows/
        └── ci.yml                 # GitHub Actions CI pipeline
```

---

## Setup

### Prerequisites
- Python 3.10 or newer
- A [Groq API key](https://console.groq.com) (free tier available)

### 1 — Clone and enter the repo

```bash
git clone https://github.com/<your-username>/Medical-Office-FAQ-Assistant.git
cd Medical-Office-FAQ-Assistant
```

### 2 — Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Configure your API key

```bash
cp .env.example .env
# Open .env and replace "your_groq_api_key_here" with your real key
```

### 5 — Run the application

```bash
python Main.py
```

On first run the sentence-transformers model (~80 MB) downloads and all documents are indexed. Subsequent runs load the index instantly.

**Optional flags:**

```bash
python Main.py --reset                  # Wipe and rebuild the vector index
python Main.py --data-dir ./data        # Custom document folder
python Main.py --db-dir ./chroma_db     # Custom ChromaDB folder
```

---

## Running Tests

```bash
pytest tests/ -v
```

All tests use mocks — **no GROQ_API_KEY and no real model required** to run the test suite.

---

## Docker

### Build the image

```bash
docker build -t medical-faq-rag .
```

### Run the container (interactive)

```bash
docker run -it --env-file .env -v $(pwd)/chroma_db:/app/chroma_db medical-faq-rag
```

- `--env-file .env` — injects your `GROQ_API_KEY` without baking it into the image
- `-v $(pwd)/chroma_db:/app/chroma_db` — mounts the vector DB so it persists between container runs

### Reset the index inside a container

```bash
docker run -it --env-file .env -v $(pwd)/chroma_db:/app/chroma_db medical-faq-rag python Main.py --reset
```

### Push to Docker Hub (for interview)

```bash
docker tag medical-faq-rag <your-dockerhub-username>/medical-faq-rag:latest
docker push <your-dockerhub-username>/medical-faq-rag:latest
```

Interviewer pull command:

```bash
docker pull <your-dockerhub-username>/medical-faq-rag:latest
docker run -it --env-file .env <your-dockerhub-username>/medical-faq-rag:latest
```

---

## CI / CD

GitHub Actions runs automatically on every push and pull request to `main`:

1. **Test job** — installs dependencies, runs `pytest tests/ -v`
2. **Docker job** — builds the Docker image and verifies the container starts (only runs if tests pass)

See `.github/workflows/ci.yml` for full configuration.
