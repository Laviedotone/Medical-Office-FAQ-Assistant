# REFACTORING.md
## CS325 Project 2 — SOLID Refactoring Report

---

## SOLID Principles Implemented

### 1. Open/Closed Principle (OCP)

**Which principle:** Open/Closed — software entities should be open for extension but closed for modification.

**Problem in Project 1:**

`document_loader.py` contained a single `DocumentLoader` class with one monolithic `load_file` method that used `if/elif` chains to handle each file type:

```python
# BEFORE — Project 1 (violates OCP)
class DocumentLoader:
    def load_file(self, path: Path) -> List[Dict]:
        if path.suffix == ".pdf":
            # 20 lines of PDF logic...
        elif path.suffix == ".docx":
            # 15 lines of DOCX logic...
        elif path.suffix == ".txt":
            # 10 lines of TXT logic...
        # To add .csv support → must EDIT this method (violates OCP)
```

Every time a new document format was needed (e.g., `.csv`, `.md`), a developer had to open and modify `DocumentLoader` directly — risking breaking the PDF and DOCX paths in the process.

**How it was fixed — Project 2:**

```python
# AFTER — Project 2 (OCP compliant)

# src/interfaces/base_loader.py
class BaseLoader(ABC):
    @abstractmethod
    def load(self, file_path: Path) -> List[Dict]:
        pass

# src/loaders/txt_loader.py  — ONE class, ONE format
class TXTLoader(BaseLoader):
    def load(self, file_path: Path) -> List[Dict]:
        text = file_path.read_text(encoding="utf-8")
        return [{"text": text, "source": file_path.name, "page": 1}]

# src/loaders/loader_registry.py  — maps extensions → loaders
class LoaderRegistry:
    def register(self, extension: str, loader: BaseLoader) -> None:
        self._registry[extension] = loader

    def load_directory(self, data_dir: Path) -> List[Dict]:
        for file in data_dir.iterdir():
            loader = self._registry.get(file.suffix)
            if loader:
                yield from loader.load(file)

# Main.py — extend WITHOUT modifying any existing class
registry = LoaderRegistry()
registry.register(".txt",  TXTLoader())
registry.register(".pdf",  PDFLoader())
registry.register(".docx", DOCXLoader())
registry.register(".csv",  CSVLoader())   # ← new format: zero changes to existing code
```

`LoaderRegistry` and all existing loaders stay untouched. Extension is purely additive.

---

### 2. Dependency Inversion Principle (DIP)

**Which principle:** Dependency Inversion — high-level modules should not depend on low-level modules; both should depend on abstractions.

**Problem in Project 1:**

`main.py` and the pipeline directly imported and instantiated concrete classes. The `Retriever` was essentially hand-coded to use the specific `Embedder` and `VectorStore` classes:

```python
# BEFORE — Project 1 (violates DIP)
from embedder import Embedder           # concrete
from vector_store import VectorStore    # concrete

embedder = Embedder()                   # high-level wired to low-level
store    = VectorStore()
# Changing the embedding model → must edit main.py AND retriever logic
# Testing Retriever requires loading a real 80MB model
```

This made unit testing impossible without loading the real sentence-transformers model, and swapping models required touching multiple files.

**How it was fixed — Project 2:**

```python
# AFTER — Project 2 (DIP compliant)

# src/interfaces/base_embedder.py
class BaseEmbedder(ABC):
    @abstractmethod
    def embed_chunks(self, texts: List[str]) -> List[List[float]]: ...
    @abstractmethod
    def embed_query(self, query: str) -> List[float]: ...

# src/interfaces/base_store.py
class BaseVectorStore(ABC):
    @abstractmethod
    def add(self, ...): ...
    @abstractmethod
    def query(self, ...): ...

# src/retriever.py — depends ONLY on abstractions
class Retriever:
    def __init__(self, embedder: BaseEmbedder, vector_store: BaseVectorStore):
        self._embedder = embedder    # ← abstraction, not concrete class
        self._store    = vector_store

# Main.py — concrete classes wired ONLY here (Composition Root)
retriever = Retriever(
    embedder=SentenceEmbedder(),     # inject concrete
    vector_store=ChromaVectorStore() # inject concrete
)

# tests/test_retriever.py — test with a Mock, no real model needed
class MockEmbedder(BaseEmbedder):
    def embed_query(self, query): return [0.1, 0.2, 0.3]
    def embed_chunks(self, texts): return [[0.1, 0.2, 0.3]] * len(texts)

retriever = Retriever(MockEmbedder(), MockVectorStore(...))
# ↑ Runs in milliseconds. No 80MB download. No Chroma process.
```

The same pattern applies to `BaseGenerator` — `GroqGenerator` is never imported by the QA loop; it receives a `BaseGenerator` instance injected from `Main.py`.

---

## Summary Table

| Principle | Where Applied | Benefit |
|-----------|--------------|---------|
| OCP | `LoaderRegistry` + per-format loader classes | Add new file formats with zero changes to existing code |
| DIP | `BaseEmbedder`, `BaseVectorStore`, `BaseGenerator` interfaces + `Retriever` | Full unit testability without real models or API keys; trivial model swaps |
