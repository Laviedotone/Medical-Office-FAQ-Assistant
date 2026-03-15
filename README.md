# 🏥 Medical Office FAQ RAG Assistant
### CS325 — Project 1B | Spring 2026

A Retrieval-Augmented Generation (RAG) chatbot that lets patients and staff ask natural-language questions about **Greenfield Family Medical Clinic** policies. The assistant searches internal clinic documents, retrieves the most relevant text, and generates a grounded, source-cited answer — it never fabricates information outside the provided documents.

---

## Use Case

**Client:** Greenfield Family Medical Clinic  
**Problem:** Patients frequently call the front desk with routine questions about office hours, co-pays, prescription refills, and privacy rights. These answers are buried in lengthy policy PDFs.  
**Solution:** An AI assistant that gives instant, accurate answers strictly from clinic documents, reducing call volume and giving patients 24/7 access to policy information.

---

## Project Structure

```
Medical-Office-FAQ-Assistant/
│
├── data/                                   # Source documents
│   ├── patient_handbook.txt                # Office hours, registration, appointments
│   ├── insurance_billing_faq.txt           # Accepted insurance, co-pays, billing
│   ├── prescription_medication_policy.txt  # Refills, controlled substances
│   ├── hipaa_privacy_notice.txt            # Patient rights, data privacy (HIPAA)
│   └── preventive_care_guidelines.txt      # Screenings, vaccines, chronic care
│
├── src/                                    # RAG pipeline modules
│   ├── __init__.py
│   ├── document_loader.py                  # Stage 1: Load PDF/DOCX/TXT files
│   ├── chunker.py                          # Stage 2: Split text into chunks
│   ├── embedder.py                         # Stage 3: Convert text → vectors
│   ├── vector_store.py                     # Stage 4: Store/query ChromaDB
│   ├── retriever.py                        # Stage 5: MMR-ranked retrieval
│   └── generator.py                        # Stage 6: LLM generation + citations
│
├── chroma_db/                              # Auto-created on first run (gitignored)
├── venv/                                   # Virtual environment (gitignored)
│
├── .env                                    # Your API key — never pushed to GitHub
├── .env.example                            # Safe template for new users
├── .gitignore                              # Excludes .env, venv/, chroma_db/
├── Main.py                                 # Entry point + CLI loop
├── requirements.txt                        # Python dependencies
└── README.md                               # This file
```

---

## Installation

**Prerequisites:** Python 3.10 or later, pip

### Step 1 — Clone the repository
```bash
git clone https://github.com/Laviedotone/Medical-Office-FAQ-Assistant.git
cd Medical-Office-FAQ-Assistant
```

### Step 2 — Create and activate a virtual environment

**Mac/Linux (Git Bash):**
```bash
python -m venv venv
source venv/bin/activate
```

**Windows Command Prompt:**
```bash
python -m venv venv
venv\Scripts\activate
```

You only create the venv once. Every time you reopen a terminal, just run the activate command again. You will know it is active when you see `(venv)` at the start of your terminal prompt.

> **Tip for Windows users:** Git Bash is recommended over Command Prompt. It supports Unix-style commands (`ls`, `rm`, `source`) that are consistent with most development documentation.

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

This will take 2–4 minutes on first install as it downloads PyTorch and other large packages. Let it finish completely without interrupting it.

### Step 4 — Create your `.env` file

Create a file named `.env` in the project root (same level as `Main.py`) and add your Groq API key. Get a free key at **https://console.groq.com** — no credit card required, just sign up and copy the key that starts with `gsk_`.

```
GROQ_API_KEY=gsk_your_key_here
```

> **Note:** The `.env` file is listed in `.gitignore` and will never be pushed to GitHub. See `.env.example` for the template format.

> **Note on embeddings:** No OpenAI key is needed. Embeddings are generated locally using `sentence-transformers/all-MiniLM-L6-v2`, which downloads once (~80MB) on first run and then runs entirely on your machine for free.

---

## Running the Application

### First run (builds the vector index from documents)

```bash
python Main.py
```

On first run, the application automatically:
1. Downloads the `all-MiniLM-L6-v2` embedding model (~80MB, one time only)
2. Loads all files from `data/`
3. Splits them into overlapping chunks (105 chunks from 5 documents)
4. Embeds every chunk locally using `all-MiniLM-L6-v2` (no API call)
5. Stores the vectors in `chroma_db/` on disk

This takes approximately **30–90 seconds** on first run. Subsequent runs skip ingestion and launch immediately.

### Subsequent runs (index already built)

```bash
python Main.py
```

The existing ChromaDB index is loaded from disk. No embedding API calls are made. The app jumps straight to the Q&A prompt.

### Rebuild the index (after adding new documents)

```bash
python Main.py --reset
```

### Custom paths

```bash
python Main.py --data-dir ./my_docs --db-dir ./my_db
```
---

## Example Session

```
╔══════════════════════════════════════════════════════════════╗
║       Greenfield Family Medical Clinic — FAQ Assistant       ║
║              Powered by RAG  |  CS325 Project 1B             ║
╚══════════════════════════════════════════════════════════════╝
Type your question and press Enter.
Commands:  'quit' or 'exit' to stop | 'reset' to rebuild the index

You: What is the cancellation policy?

MedBot is thinking...

────────────────────────────────────────────────────────────────
MedBot: We require at least 24 hours notice to cancel or reschedule
an appointment. Cancellations made with less than 24 hours notice,
or no-shows without contact, will be subject to a $35 missed
appointment fee. This fee is not covered by insurance and is the
patient's responsibility.

Three or more missed appointments within a 12-month period may
result in discharge from the practice.

Sources:
- patient_handbook.txt, Page 1
────────────────────────────────────────────────────────────────

[Retrieved 3 chunk(s) for context]
  1. patient_handbook.txt (page 1) — similarity: 0.812
  2. patient_handbook.txt (page 1) — similarity: 0.643
  3. insurance_billing_faq.txt (page 1) — similarity: 0.301

You: What payments are acceptable?

MedBot is thinking...

────────────────────────────────────────────────────────────────
MedBot: According to our clinic's policies, we accept cash, Visa,
MasterCard, Discover, American Express, and HSA/FSA debit cards
for co-pays, deductibles, and outstanding balances at time of service.

Sources:
- insurance_billing_faq.txt, Page 1
- patient_handbook.txt, Page 1
────────────────────────────────────────────────────────────────

You: exit
Goodbye!
```

---

## Architecture & Design Decisions

### Stage 1 — Document Ingestion (`document_loader.py`)

| Format | Library | Special Handling |
|--------|---------|-----------------|
| PDF    | `pdfplumber` | Tables extracted per-page and converted to markdown; page number stored in metadata |
| DOCX   | `python-docx` | Paragraphs joined; whole document = page 1 |
| TXT    | Built-in `open()` | UTF-8 with latin-1 fallback |

Metadata stored with every page: `source` (filename) and `page` (1-based page number). This flows through all subsequent stages to enable accurate citations.

### Stage 2 — Chunking (`chunker.py`)

- **Splitter:** `RecursiveCharacterTextSplitter` (langchain-text-splitters)
- **Chunk size:** 500 characters (~100 words)
- **Overlap:** 80 characters

**Why 500 chars?**  
Policy sentences average 20–30 words. A 500-char chunk captures 3–5 complete sentences — enough context for the LLM to understand a policy, but small enough that similarity search returns precise, targeted passages rather than entire pages.

**Why overlap?**  
An 80-char overlap ensures that sentences near chunk boundaries appear fully in at least one chunk. Without overlap, a critical sentence could be split across two chunks and missed by retrieval.

**Separator priority:** `\n\n` (paragraph) → `\n` (line) → `. ` (sentence) → space → character. This respects the document's natural structure.

### Stage 3 — Embedding (`embedder.py`)

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (local, free)
- **Dimensions:** 384
- **Runs on:** Your machine (CPU) — no API key, no internet after first download

The **same model** is used for document chunks AND user queries. This is mandatory — if the query is embedded with a different model, the vectors live in different spaces and similarity scores are meaningless. The model downloads once (~80MB) to `~/.cache/huggingface/` and is reused on every run.

### Stage 4 — Vector Storage (`vector_store.py`)

- **Database:** ChromaDB (local, file-backed)
- **Distance metric:** Cosine similarity
- **Index algorithm:** HNSW (built into ChromaDB)

ChromaDB was chosen over Pinecone for local development because it requires zero configuration and persists to disk automatically. Each stored item includes: unique `chunk_id`, the `text` payload, and metadata (`source`, `page`).

> **Note:** The `chromadb.config.Settings` import was removed as it is no longer required in ChromaDB 0.5+. The `PersistentClient` handles configuration directly.

### Stage 5 — Retrieval (`retriever.py`)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Candidate pool | Top 10 | Gives MMR enough options to diversify from |
| Final returned chunks | Top 5 | ~1,500–2,000 chars of context without saturating the LLM context window |
| Similarity threshold | 0.25 | Below this, no chunk is relevant; return "not found" rather than hallucinate |
| MMR lambda | 0.6 | Slightly relevance-biased; prevents all 5 chunks from the same paragraph |

**MMR (Maximal Marginal Relevance):**  
Standard top-K retrieval often returns 5 near-duplicate consecutive paragraphs. MMR iteratively selects the next chunk that maximises `λ·relevance - (1-λ)·redundancy`. Result: broader, more useful context coverage.

### Stage 6 — Generation (`generator.py`)

- **Model:** `llama-3.3-70b-versatile` via Groq API (free tier)
- **Temperature:** 0.1 (near-deterministic; minimises creative hallucination)
- **Max tokens:** 800

**System prompt design principles:**
1. Hard prohibition on going outside the provided context (`ONLY`, `NEVER`, `EXCLUSIVELY`)
2. Explicit fallback response when the answer is not in documents
3. Mandatory `Sources:` section in every answer
4. Chunks are labeled `[Source 1 | filename | Page N]` so the model can cite naturally

---

## Adding New Documents

1. Drop any `.pdf`, `.docx`, or `.txt` file into the `data/` folder.
2. Run `python Main.py --reset` to rebuild the index.
3. The new content is immediately searchable.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Make sure venv is activated: `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux) |
| `Invalid API Key` | Check your `.env` file — key must start with `gsk_`, no quotes around it |
| `Import langchain_text_splitter not found` | Use `from langchain_text_splitters import` (note the **s** at the end) |
| App is slow on first run | Normal — embedding model is downloading (~80MB). Only happens once. |
| VS Code shows red import errors | Press Ctrl+Shift+P → `Python: Select Interpreter` → pick the venv path |
| `chromadb.config` import error | Delete that import line from `vector_store.py` — not needed in ChromaDB 0.5+ |

---

## Limitations

- **No image understanding:** Images or diagrams inside PDFs are not parsed. Text surrounding images is captured, but flowcharts/graphs are not readable.
- **Scanned PDFs:** If a PDF is a scanned image (not text-selectable), pdfplumber will return empty text. Add pytesseract + pdf2image for OCR support.
- **English only:** The embedding model and system prompt are English-only.
- **Internet required for generation:** Groq API calls require an internet connection. Embeddings run fully offline after the first model download.

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `groq` | ≥0.9.0 | Chat completions via Groq API (free tier) |
| `sentence-transformers` | ≥3.0.0 | Local embeddings — no API key needed |
| `langchain-text-splitters` | ≥0.2.0 | RecursiveCharacterTextSplitter for chunking |
| `chromadb` | ≥0.5.0 | Local vector database with HNSW indexing |
| `pdfplumber` | ≥0.10.0 | PDF text + table extraction |
| `python-docx` | ≥1.1.0 | Word document parsing |
| `python-dotenv` | ≥1.0.0 | Loads `.env` file for API key management |

---

## Author

**Mereweneza Lavie** | CS325 — Spring 2026