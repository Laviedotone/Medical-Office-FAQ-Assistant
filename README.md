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
