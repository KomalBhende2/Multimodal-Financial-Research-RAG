"""
PostgreSQL + pgvector Document Indexer
--------------------------------------
Bridges EmbeddingGenerator output to the PostgreSQL `chunks` table
used by Retriever, with SHA-256 checksum deduplication.
"""

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import psycopg2
from dotenv import load_dotenv

load_dotenv()

DEFAULT_DB_URL = "postgresql://postgres:password@127.0.0.1:5432/findoctest"


def get_database_url() -> str:
    """Return PostgreSQL connection URL from environment variables."""
    return os.environ.get("DATABASE_URL", DEFAULT_DB_URL)


def compute_file_checksum(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


def normalize_company_id(filename: str, company_id: Optional[str] = None) -> str:
    """Derive a clean company/document scope identifier."""
    if company_id and company_id.strip():
        return re.sub(r"[^a-z0-9_]+", "_", company_id.strip().lower()).strip("_")
    stem = Path(filename).stem.lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return cleaned[:48] or "uploaded_doc"


class PostgresIndexer:
    """Indexes chunked and embedded documents into PostgreSQL/pgvector."""

    def __init__(self, db_url: Optional[str] = None):
        self.db_url = db_url or get_database_url()

    def ensure_schema(self) -> None:
        """Ensure the chunks table and pgvector extension exist."""
        conn = psycopg2.connect(self.db_url)
        try:
            cur = conn.cursor()
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id SERIAL PRIMARY KEY,
                    chunk_id VARCHAR,
                    collection VARCHAR,
                    embedding vector(1024),
                    payload JSON,
                    company_id VARCHAR
                );
                """
            )
            conn.commit()
            cur.close()
        finally:
            conn.close()

    def delete_company_documents(self, company_id: str) -> int:
        """Delete all indexed chunks for a specific company_id."""
        conn = psycopg2.connect(self.db_url)
        try:
            cur = conn.cursor()
            cur.execute("DELETE FROM chunks WHERE company_id = %s;", (company_id,))
            deleted = cur.rowcount
            conn.commit()
            cur.close()
            return int(deleted)
        finally:
            conn.close()

    def clear_all_documents(self) -> int:
        """Delete all indexed chunks from PostgreSQL."""
        conn = psycopg2.connect(self.db_url)
        try:
            cur = conn.cursor()
            cur.execute("DELETE FROM chunks;")
            deleted = cur.rowcount
            conn.commit()
            cur.close()
            return int(deleted)
        finally:
            conn.close()

    def is_document_indexed(self, checksum: str, company_id: Optional[str] = None) -> int:
        """Return count of existing chunks matching the given file checksum."""
        conn = psycopg2.connect(self.db_url)
        try:
            cur = conn.cursor()
            if company_id:
                cur.execute(
                    "SELECT COUNT(*) FROM chunks WHERE company_id = %s AND payload->>'checksum' = %s;",
                    (company_id, checksum),
                )
            else:
                cur.execute(
                    "SELECT COUNT(*) FROM chunks WHERE payload->>'checksum' = %s;",
                    (checksum,),
                )
            count = cur.fetchone()[0]
            cur.close()
            return int(count)
        finally:
            conn.close()

    def list_indexed_documents(self) -> List[Dict[str, Any]]:
        """List distinct indexed documents and chunk counts from PostgreSQL."""
        conn = psycopg2.connect(self.db_url)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT
                    company_id,
                    COALESCE(payload->>'filename', payload->>'document_type', 'Unknown') AS doc_name,
                    COALESCE(payload->>'checksum', '') AS checksum,
                    COUNT(*) AS chunk_count
                FROM chunks
                GROUP BY company_id, doc_name, checksum
                ORDER BY doc_name ASC;
                """
            )
            rows = cur.fetchall()
            cur.close()
            return [
                {
                    "company_id": r[0],
                    "filename": r[1],
                    "checksum": r[2],
                    "chunk_count": r[3],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def index_document(
        self,
        document: Any,
        pdf_path: Path,
        embedder: Any = None,
        company_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Chunk, embed (if embedder provided), and store a parsed Document into PostgreSQL `chunks`.
        Skips indexing if the exact file checksum is already stored.
        """
        pdf_path = Path(pdf_path)
        checksum = compute_file_checksum(pdf_path)
        target_company = normalize_company_id(pdf_path.name, company_id)

        self.ensure_schema()

        existing_count = self.is_document_indexed(checksum, company_id=target_company)
        if existing_count > 0:
            return {
                "status": "skipped_duplicate",
                "filename": pdf_path.name,
                "company_id": target_company,
                "checksum": checksum,
                "chunks_indexed": existing_count,
            }

        if embedder is not None:
            chunks = embedder.create_chunks(document)
        else:
            from retrieval.chunk_formatter import ChunkFormatter
            formatter = ChunkFormatter()
            chunks = []
            for page in document.pages:
                chunks.extend(formatter.create_chunks(page))

        if not chunks:
            return {
                "status": "empty",
                "filename": pdf_path.name,
                "company_id": target_company,
                "checksum": checksum,
                "chunks_indexed": 0,
            }

        if embedder is not None:
            # Encode in-process to avoid multiprocessing spawn issues inside Streamlit on Windows
            texts = [c["text"] for c in chunks]
            vectors = embedder.model.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            vector_lists = [v.tolist() for v in vectors]
        else:
            vector_lists = [[0.0] * 1024 for _ in chunks]

        doc_id = str(uuid.uuid4())
        total_chunks = len(chunks)

        conn = psycopg2.connect(self.db_url)
        try:
            cur = conn.cursor()
            insert_sql = """
                INSERT INTO chunks (chunk_id, collection, embedding, payload, company_id)
                VALUES (%s, %s, %s::vector, %s::json, %s);
            """
            for idx, (chunk, vec_list) in enumerate(zip(chunks, vector_lists)):
                chunk_id = chunk.get("chunk_id") or str(uuid.uuid4())
                meta = dict(chunk.get("metadata", {}))
                meta.update(
                    {
                        "chunk_id": chunk_id,
                        "chunk_index": idx,
                        "total_chunks": total_chunks,
                        "text": chunk["text"],
                        "doc_id": doc_id,
                        "document_id": doc_id,
                        "checksum": checksum,
                        "filename": pdf_path.name,
                        "filepath": str(pdf_path),
                        "company_id": target_company,
                        "company_name": target_company,
                        "doc_type": meta.get("document_type", "Financial Filing"),
                        "section": meta.get("heading", ""),
                        "section_heading": meta.get("heading", ""),
                    }
                )
                vec_str = "[" + ",".join(f"{float(x):.6f}" for x in vec_list) + "]"
                cur.execute(
                    insert_sql,
                    (
                        chunk_id,
                        "text_chunks",
                        vec_str,
                        json.dumps(meta, ensure_ascii=False),
                        target_company,
                    ),
                )
            conn.commit()
            cur.close()
        finally:
            conn.close()

        return {
            "status": "indexed",
            "filename": pdf_path.name,
            "company_id": target_company,
            "checksum": checksum,
            "chunks_indexed": total_chunks,
        }
