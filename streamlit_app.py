"""
Streamlit Web Application
-------------------------
Hybrid RAG-Based Financial Document Question Answering System
Workflow: PDF upload -> document processing -> indexing -> user question ->
          hybrid retrieval -> reranking -> Gemini answer with citations
"""

import gc
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is in sys.path and load environment variables
sys.path.append(str(Path(__file__).parent))
load_dotenv()

import config  # noqa: E402, F401 (applies global SSL/UTF-8 configuration)
from retrieval.pg_indexer import PostgresIndexer, compute_file_checksum, get_database_url  # noqa: E402
from retrieval.synthesis import RAGSynthesizer  # noqa: E402

DOCS_DIR = Path("data/documents")
DOCS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# CACHED RESOURCES (Prevent model reloads on Streamlit reruns)
# ==============================================================================
@st.cache_resource(show_spinner=False)
def get_indexer() -> PostgresIndexer:
    indexer = PostgresIndexer()
    indexer.ensure_schema()
    return indexer


@st.cache_resource(show_spinner=False)
def get_retriever():
    from retrieval.retriever import Retriever
    return Retriever()


@st.cache_resource(show_spinner=False)
def get_synthesizer() -> RAGSynthesizer:
    return RAGSynthesizer()


def serialize_evidence(evidence_list: List[Any]) -> List[Dict[str, Any]]:
    """Convert Evidence objects into plain dicts for session_state persistence."""
    serialized = []
    for idx, ev in enumerate(evidence_list, 1):
        ctype = getattr(ev, "content_type", None) or getattr(ev, "source_type", "text")
        serialized.append(
            {
                "index": idx,
                "document": ev.document,
                "page": ev.page,
                "content_type": ctype,
                "score": float(getattr(ev, "retrieval_score", 0.0) or 0.0),
                "text": ev.text,
            }
        )
    return serialized


def render_evidence_panels(citations: List[Dict[str, Any]]) -> None:
    """Render expandable evidence panels with document, page, content type, and passage."""
    if not citations:
        return
    st.markdown(f"**Evidence Used ({len(citations)} chunks):**")
    for cit in citations:
        header = (
            f"[Evidence {cit['index']}] {cit['document']} | "
            f"Page {cit['page']} | Type: {cit['content_type'].upper()} | "
            f"Score: {cit['score']:.3f}"
        )
        with st.expander(header, expanded=False):
            st.markdown(
                f"**Document:** `{cit['document']}` &nbsp;|&nbsp; "
                f"**Page:** `{cit['page']}` &nbsp;|&nbsp; "
                f"**Content Type:** `{cit['content_type']}`"
            )
            st.text(cit["text"])


# ==============================================================================
# PAGE CONFIGURATION & SESSION STATE
# ==============================================================================
st.set_page_config(
    page_title="Hybrid RAG Financial Document Q&A",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "indexed_docs_cache" not in st.session_state:
    st.session_state.indexed_docs_cache = None
if "last_ingest_results" not in st.session_state:
    st.session_state.last_ingest_results = []
if "selected_company_filter" not in st.session_state:
    st.session_state.selected_company_filter = "All Indexed Documents"


def refresh_indexed_docs() -> List[Dict[str, Any]]:
    """Query PostgreSQL for currently indexed documents."""
    try:
        docs = get_indexer().list_indexed_documents()
        st.session_state.indexed_docs_cache = docs
        return docs
    except Exception as e:
        st.session_state.indexed_docs_cache = []
        st.sidebar.error(f"Database error: {e}")
        return []


if st.session_state.indexed_docs_cache is None:
    refresh_indexed_docs()

indexed_docs = st.session_state.indexed_docs_cache or []
has_indexed_docs = len(indexed_docs) > 0


# ==============================================================================
# SIDEBAR: UPLOAD, INDEXING & SYSTEM STATUS
# ==============================================================================
st.sidebar.title("📄 Financial Document Q&A")
st.sidebar.caption("Hybrid PGVector + Cross-Encoder + Gemini")

low_memory_mode = st.sidebar.checkbox(
    "Low-Memory Mode (PostgreSQL FTS)",
    value=True,
    help="Skips loading 1.3GB+ local PyTorch models to prevent Windows pagefile crashes (os error 1455). Uncheck if you have 16GB+ free RAM/pagefile.",
)

st.sidebar.markdown("### 1. Upload PDF Filings")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more financial PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    help="Annual reports, financial statements, investor presentations, or DRHPs.",
)

process_btn = st.sidebar.button(
    "Process and Index",
    type="primary",
    disabled=not uploaded_files,
    use_container_width=True,
)

if process_btn and uploaded_files:
    results = []
    progress_bar = st.sidebar.progress(0)
    status_box = st.sidebar.empty()

    try:
        indexer = get_indexer()
        pipeline = None
        embedder = None

        total_files = len(uploaded_files)
        for i, up_file in enumerate(uploaded_files):
            status_box.info(f"Checking `{up_file.name}` ({i + 1}/{total_files})...")
            target_path = DOCS_DIR / up_file.name
            with open(target_path, "wb") as f:
                f.write(up_file.getbuffer())

            checksum = compute_file_checksum(target_path)
            existing_count = indexer.is_document_indexed(checksum)
            if existing_count > 0:
                from retrieval.pg_indexer import normalize_company_id
                results.append(
                    {
                        "status": "skipped_duplicate",
                        "filename": up_file.name,
                        "company_id": normalize_company_id(up_file.name),
                        "chunks_indexed": existing_count,
                    }
                )
            else:
                if pipeline is None:
                    status_box.info("Loading document parser (Docling + OCR)...")
                    from ingestion.pipeline import IngestionPipeline
                    pipeline = IngestionPipeline(batch_size=2)
                status_box.info(f"Extracting text, tables, charts & OCR from `{up_file.name}`...")
                document = pipeline.process_pdf(target_path)

                # Free Docling/OCR before loading BGE-Large to avoid Windows pagefile exhaustion (OS error 1455)
                del pipeline
                pipeline = None
                gc.collect()

                if not low_memory_mode and embedder is None:
                    status_box.info("Loading embedding model...")
                    from retrieval.embeddings import EmbeddingGenerator
                    embedder = EmbeddingGenerator()
                status_box.info(f"Chunking & indexing `{up_file.name}` into PostgreSQL...")
                res = indexer.index_document(document, target_path, embedder=embedder)
                results.append(res)

            progress_bar.progress((i + 1) / total_files)

        if pipeline is not None:
            del pipeline
        if embedder is not None:
            del embedder
        gc.collect()

        status_box.empty()
        st.session_state.last_ingest_results = results
        refresh_indexed_docs()
        indexed_docs = st.session_state.indexed_docs_cache or []
        has_indexed_docs = len(indexed_docs) > 0

        active_res = next(
            (r for r in results if r.get("status") in {"indexed", "skipped_duplicate"} and r.get("company_id")),
            None,
        )
        if active_res is not None:
            st.session_state.selected_company_filter = active_res["company_id"]

    except Exception as e:
        status_box.empty()
        st.sidebar.error(f"Processing failed: {e}")

if st.session_state.last_ingest_results:
    for res in st.session_state.last_ingest_results:
        if res["status"] == "indexed":
            st.sidebar.success(f"Indexed `{res['filename']}` ({res['chunks_indexed']} chunks)")
        elif res["status"] == "skipped_duplicate":
            st.sidebar.info(f"Skipped `{res['filename']}` (already indexed: {res['chunks_indexed']} chunks)")
        else:
            st.sidebar.warning(f"`{res['filename']}` produced 0 indexable chunks.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 2. Indexed Documents")
if st.sidebar.button("Refresh Indexed List", use_container_width=True):
    indexed_docs = refresh_indexed_docs()
    has_indexed_docs = len(indexed_docs) > 0

indexed_filenames = {d["filename"] for d in indexed_docs}
unindexed_uploads = [f.name for f in (uploaded_files or []) if f.name not in indexed_filenames]
can_ask = has_indexed_docs and not unindexed_uploads

if has_indexed_docs:
    company_scopes = ["All Indexed Documents"] + sorted({d["company_id"] for d in indexed_docs if d["company_id"]})
    default_idx = (
        company_scopes.index(st.session_state.selected_company_filter)
        if st.session_state.selected_company_filter in company_scopes
        else 0
    )
    selected_scope = st.sidebar.selectbox(
        "Search Scope",
        options=company_scopes,
        index=default_idx,
    )
    st.session_state.selected_company_filter = selected_scope

    with st.sidebar.expander(f"View Indexed Files ({len(indexed_docs)})", expanded=False):
        for d in indexed_docs:
            st.caption(f"• `{d['filename']}` (`{d['company_id']}`) — {d['chunk_count']} chunks")

    col_del1, col_del2 = st.sidebar.columns(2)
    with col_del1:
        if selected_scope != "All Indexed Documents":
            if st.button("Delete Selected", use_container_width=True):
                deleted = get_indexer().delete_company_documents(selected_scope)
                st.session_state.selected_company_filter = "All Indexed Documents"
                st.session_state.last_ingest_results = []
                refresh_indexed_docs()
                st.sidebar.success(f"Deleted {deleted} chunks.")
                st.rerun()
    with col_del2:
        if st.button("Clear All DB", use_container_width=True):
            deleted = get_indexer().clear_all_documents()
            st.session_state.selected_company_filter = "All Indexed Documents"
            st.session_state.last_ingest_results = []
            st.session_state.chat_history = []
            refresh_indexed_docs()
            st.sidebar.success(f"Cleared {deleted} chunks.")
            st.rerun()
else:
    st.sidebar.warning("No documents indexed yet. Upload a PDF above to begin.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 3. Connection Status")
db_url = get_database_url()
db_host = db_url.split("@")[-1] if "@" in db_url else "configured"
st.sidebar.info(f"**PostgreSQL:** `{db_host}`")

if os.environ.get("GEMINI_API_KEY"):
    st.sidebar.success("Gemini API Key: Configured")
else:
    st.sidebar.warning("Gemini API Key: Not set (Offline fallback active)")

if st.sidebar.button("Clear Chat History", use_container_width=True):
    st.session_state.chat_history = []


# ==============================================================================
# MAIN WORKSPACE: QUESTION ANSWERING & SESSION CHAT HISTORY
# ==============================================================================
st.title("📈 Hybrid RAG Financial Document Q&A")
st.markdown(
    "Ask questions about your uploaded financial PDFs. Answers are grounded strictly in retrieved "
    "text, tables, charts, and OCR passages with inline `[Evidence N]` citations."
)

if not has_indexed_docs:
    st.info("Upload one or more PDF files in the sidebar and click **Process and Index** to enable Question Answering.")
elif unindexed_uploads:
    st.warning(
        f"Uploaded file(s) not indexed yet: **{', '.join(unindexed_uploads)}**. "
        "Click **Process and Index** in the left sidebar first before asking questions."
    )

with st.form(key="qa_form", clear_on_submit=False):
    user_question = st.text_input(
        "Ask a financial question:",
        placeholder="e.g., What was the company's total revenue in FY2024?",
        disabled=not can_ask,
    )
    col_ask, col_topk, col_thresh = st.columns([2, 1, 1])
    with col_ask:
        ask_clicked = st.form_submit_button(
            "Ask",
            type="primary",
            disabled=not can_ask,
            use_container_width=True,
        )
    with col_topk:
        top_k = st.number_input("Top-K Chunks", min_value=2, max_value=20, value=12, disabled=not can_ask)
    with col_thresh:
        threshold = st.slider("Score Threshold", min_value=0.10, max_value=0.80, value=0.35, step=0.05, disabled=not can_ask)

if ask_clicked:
    cleaned_q = (user_question or "").strip()
    if not cleaned_q:
        st.warning("Please enter a question before clicking Ask.")
    else:
        scope = st.session_state.selected_company_filter
        company_filter = None if scope == "All Indexed Documents" else scope

        with st.spinner("Running hybrid retrieval, Cross-Encoder reranking, and Gemini synthesis..."):
            try:
                retriever = get_retriever()
                synthesizer = get_synthesizer()

                evidence = retriever.search(
                    cleaned_q,
                    top_k=int(top_k),
                    initial_fetch=120,
                    threshold=float(threshold),
                    company_id=company_filter,
                    low_memory=low_memory_mode,
                )
                answer = synthesizer.answer_question(cleaned_q, evidence, company_id=company_filter)
                citations = serialize_evidence(evidence)

                st.session_state.chat_history.append(
                    {
                        "question": cleaned_q,
                        "scope": scope,
                        "answer": answer,
                        "citations": citations,
                    }
                )
            except Exception as e:
                st.error(f"Error answering question: {e}")

# Render session chat history (newest first so latest answer is immediately visible)
if st.session_state.chat_history:
    st.markdown("---")
    st.subheader("💬 Session Q&A History")
    for idx, turn in enumerate(reversed(st.session_state.chat_history), 1):
        with st.container():
            st.markdown(f"#### Q: {turn['question']}")
            st.caption(f"Search Scope: `{turn['scope']}`")
            st.markdown(turn["answer"])
            render_evidence_panels(turn["citations"])
            st.markdown("---")
