# Hybrid RAG-Based Financial Document Question Answering System

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16+-336791.svg)](https://www.postgresql.org/)
[![pgvector](https://img.shields.io/badge/pgvector-0.7+-green.svg)](https://github.com/pgvector/pgvector)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A multimodal Retrieval-Augmented Generation (RAG) Question Answering platform for corporate financial filings (annual reports, DRHP prospectuses, financial statements, and investor presentations). It preserves 2D spatial layouts, tables, charts, and OCR text, indexes them into PostgreSQL (`pgvector`), and answers user questions using hybrid search, Cross-Encoder reranking, and Google Gemini with strict inline page citations.

---

## System Workflow

```
PDF Upload ─► Document Processing (5-page batching, Docling, pdfplumber, 2D Spatial, OCR)
                    │
                    ▼
           Chunking & Embeddings (BAAI/bge-large-en-v1.5, 1024-dim)
                    │
                    ▼
           PostgreSQL + pgvector Indexing (SHA-256 deduplication)
                    │
                    ▼
           User Question ─► Hybrid Retrieval (70% Vector + 30% Lexical FTS)
                    │
                    ▼
           Cross-Encoder Reranking (BAAI/bge-reranker-base) + Neighbor Expansion
                    │
                    ▼
           Gemini Grounded Answer with [Evidence N] Citations & Expandable Sources
```

---

## Key Features

- **Multimodal PDF Extraction (`ingestion/`)**:
  - 5-page PyMuPDF batch slicing (`temp_pdf_batches/`) to prevent memory crashes on large filings.
  - Structured table extraction (`pdfplumber` + IBM Docling).
  - 2D Spatial Layout Engine (`spatial_layout_engine.py`) and Polar Coordinate chart reconstruction (`geometric_solvers.py`).
  - Automatic 150 DPI Tesseract OCR fallback for sparse/visual slides (`<25` words and 0 tables).
- **Deduplicated PostgreSQL + pgvector Indexing (`retrieval/pg_indexer.py`)**:
  - Computes SHA-256 file checksums so re-uploading the same PDF never creates duplicate chunks.
  - Stores chunks, metadata (`filename`, `page_number`, `chunk_type`), and 1024-dim normalized embeddings in `chunks`.
- **Hybrid Retrieval & Reranking (`retrieval/retriever.py`)**:
  - Combines dense vector similarity (`<=>`) at `0.70` weight with PostgreSQL full-text search (`ts_rank_cd`) at `0.30` weight, plus financial synonym expansion.
  - Reranks candidates with `BAAI/bge-reranker-base`, validates evidence, and expands adjacent chunks ($i \pm 1$) when sentences cross chunk boundaries.
- **Strict Grounded Q&A Synthesis (`retrieval/synthesis.py`)**:
  - Answers strictly from retrieved context wrapped in `<retrieved_data>` delimiters (treating PDF text as untrusted data, never instructions).
  - Preserves exact currency, units, and fiscal years, and evaluates `[[CALC: ...]]` comparisons in Python.
  - Explicitly states *"The requested information was not found in the uploaded documents."* when evidence is insufficient.
- **Interactive Streamlit Q&A App (`streamlit_app.py`)**:
  - Multi-PDF upload and `"Process and Index"` button with progress and error handling.
  - Question input and `"Ask"` button gated until documents are indexed.
  - Session chat history with expandable evidence panels showing document name, page number, content type (`text` / `table` / `chart` / `ocr`), and retrieved passage.

---

## Project Structure

```
├── streamlit_app.py             # Primary Streamlit Q&A web application
├── config.py                    # Global weights, thresholds, model names, and paths
├── run_ingestion.py             # CLI batch PDF processor (saves Markdown to ingestion/output/)
├── run_rag.py                   # CLI single-query RAG runner
│
├── ingestion/                   # Ingestion and spatial layout pipeline
│   ├── pipeline.py              # 5-page batched IngestionPipeline
│   ├── extractors/              # Docling, pdfplumber, and table extractors
│   ├── ocr/                     # Tesseract OCR wrapper
│   └── processors/              # SpatialLayoutEngine, PageClassifier, GeometricSolvers
│
├── retrieval/                   # Indexing, search, reranking, and synthesis
│   ├── pg_indexer.py            # PostgreSQL/pgvector indexer with SHA-256 deduplication
│   ├── retriever.py             # Hybrid retriever (PGVector + FTS + Cross-Encoder)
│   ├── synthesis.py             # RAGSynthesizer (Gemini Q&A + Python math + rules fallback)
│   ├── embeddings.py            # SentenceTransformer encoder (BAAI/bge-large-en-v1.5)
│   └── chunk_formatter.py       # 9 specialized financial chunk formats
│
├── evidence/                    # Evidence validator (length, score, company alignment)
└── models/                      # Domain dataclass definitions (Evidence, Document)
```

---

## Setup & Running the App

### 1. Prerequisites
- Python 3.12+
- PostgreSQL 16+ with the `pgvector` extension enabled
- Tesseract OCR installed on your system PATH

### 2. Environment Variables
Create a `.env` file in the project root:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
DATABASE_URL=postgresql://postgres:password@127.0.0.1:5432/findoctest
```

### 3. Run the Streamlit Q&A App
```bash
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`), upload one or more financial PDFs in the sidebar, click **Process and Index**, and ask questions in the main Q&A workspace.
