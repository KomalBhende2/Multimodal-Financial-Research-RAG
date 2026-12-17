import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evidence.validator import EvidenceValidator
from ingestion.models.document_schema import Document, Page, Paragraph
from models.evidence import Evidence
from retrieval.pg_indexer import PostgresIndexer, compute_file_checksum, normalize_company_id
from retrieval.retriever import Retriever
from retrieval.synthesis import (
    RAGSynthesizer,
    resolve_python_calculations,
    safe_eval_math,
    sanitize_citations,
)


class TestQAPipeline(unittest.TestCase):
    """CI-ready unit tests for the Hybrid RAG Q&A pipeline using mocks."""

    # ------------------------------------------------------------------
    # 1. PostgresIndexer tests
    # ------------------------------------------------------------------
    def test_normalize_company_id_and_checksum(self):
        self.assertEqual(normalize_company_id("Bank_Of_Maharashtra_full (4).pdf"), "bank_of_maharashtra_full_4")
        self.assertEqual(normalize_company_id("any.pdf", company_id="Ratnaveer!"), "ratnaveer")

        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"sample pdf bytes")
            tmp_path = Path(tmp.name)
        try:
            c1 = compute_file_checksum(tmp_path)
            c2 = compute_file_checksum(tmp_path)
            self.assertEqual(c1, c2)
            self.assertEqual(len(c1), 64)
        finally:
            tmp_path.unlink(missing_ok=True)

    @patch("retrieval.pg_indexer.psycopg2.connect")
    def test_index_document_skips_duplicate(self, mock_connect):
        mock_conn = MagicMock()
        mock_cur = MagicMock()
        mock_cur.fetchone.return_value = (12,)
        mock_conn.cursor.return_value = mock_cur
        mock_connect.return_value = mock_conn

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(b"%PDF-1.4 test")
            tmp_path = Path(tmp.name)
        try:
            doc = Document(filename=tmp_path.name, pages=[Page(page_number=1, title="Test")])
            indexer = PostgresIndexer(db_url="postgresql://user:pass@localhost:5432/testdb")
            res = indexer.index_document(doc, tmp_path, embedder=None)
            self.assertEqual(res["status"], "skipped_duplicate")
            self.assertEqual(res["chunks_indexed"], 12)
        finally:
            tmp_path.unlink(missing_ok=True)

    @patch("retrieval.pg_indexer.psycopg2.connect")
    def test_index_document_low_memory_inserts_chunks(self, mock_connect):
        mock_conn = MagicMock()
        mock_cur = MagicMock()
        mock_cur.fetchone.return_value = (0,)
        mock_conn.cursor.return_value = mock_cur
        mock_connect.return_value = mock_conn

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(b"%PDF-1.4 revenue content")
            tmp_path = Path(tmp.name)
        try:
            long_text = " ".join(["revenue"] * 25)
            page = Page(
                page_number=3,
                title="Financial Highlights",
                paragraphs=[Paragraph(text=long_text)],
            )
            doc = Document(filename=tmp_path.name, pages=[page])
            indexer = PostgresIndexer(db_url="postgresql://user:pass@localhost:5432/testdb")
            res = indexer.index_document(doc, tmp_path, embedder=None)
            self.assertEqual(res["status"], "indexed")
            self.assertGreaterEqual(res["chunks_indexed"], 1)
            self.assertTrue(mock_conn.commit.called)
        finally:
            tmp_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # 2. RAGSynthesizer tests
    # ------------------------------------------------------------------
    def test_python_math_and_citation_sanitization(self):
        self.assertAlmostEqual(safe_eval_math("(1250 - 1000) / 1000 * 100"), 25.0)
        resolved = resolve_python_calculations("Growth was [[CALC: (1250 - 1000) / 1000 * 100]]%.")
        self.assertEqual(resolved, "Growth was 25.00%.")

        cleaned = sanitize_citations("Revenue grew [Evidence 1] and [Evidence 99].", max_evidence=2)
        self.assertEqual(cleaned, "Revenue grew [Evidence 1] and [unverified citation removed].")

    def test_answer_question_empty_evidence_returns_not_found(self):
        synth = RAGSynthesizer()
        ans = synth.answer_question("What was FY2024 revenue?", [])
        self.assertIn("not found in the uploaded documents", ans.lower())

    def test_answer_question_with_mocked_gemini(self):
        synth = RAGSynthesizer()
        synth.has_llm = True
        synth.primary_model_name = "gemini-2.5-flash"
        synth.secondary_model_name = "gemini-2.5-flash-lite"
        mock_model = MagicMock()
        mock_model.generate_content.return_value = SimpleNamespace(
            text="FY2024 revenue was Rs. 1,250 Cr, up [[CALC: (1250 - 1000) / 1000 * 100]]% [Evidence 1]. Invalid [Evidence 5]."
        )
        synth.primary_model = mock_model
        synth.secondary_model = mock_model

        ev = Evidence(
            company="Test Corp",
            document="annual_report.pdf",
            source_type="table",
            report_year=2024,
            page=12,
            chunk_id=1,
            text="FY2023: Rs. 1,000 Cr | FY2024: Rs. 1,250 Cr",
            embedding=[],
            retrieval_score=0.95,
        )
        ev.content_type = "table"

        ans = synth.answer_question("Compare revenue between FY2023 and FY2024.", [ev])
        self.assertIn("25.00%", ans)
        self.assertIn("[Evidence 1]", ans)
        self.assertNotIn("[Evidence 5]", ans)
        sent_prompt = mock_model.generate_content.call_args[0][0]
        self.assertIn("<retrieved_data>", sent_prompt)

    # ------------------------------------------------------------------
    # 3. EvidenceValidator tests
    # ------------------------------------------------------------------
    def test_evidence_validator_allows_semantic_synonyms_and_rejects_noise(self):
        validator = EvidenceValidator()
        valid_ev = Evidence(
            company="Test Corp",
            document="ar.pdf",
            source_type="text",
            report_year=2025,
            page=5,
            chunk_id=1,
            text="Macroeconomic headwinds and raw material price volatility may affect margins.",
            embedding=[],
            retrieval_score=0.88,
        )
        report = validator.validate_chunk("What are the major financial risks?", valid_ev)
        self.assertTrue(report["is_valid"])

        short_ev = Evidence(
            company="Test Corp",
            document="ar.pdf",
            source_type="text",
            report_year=2025,
            page=1,
            chunk_id=2,
            text="Too short",
            embedding=[],
            retrieval_score=0.5,
        )
        self.assertFalse(validator.validate_chunk("risks", short_ev)["is_valid"])

    # ------------------------------------------------------------------
    # 4. Retriever normalization & low-memory lexical ranking tests
    # ------------------------------------------------------------------
    def test_normalize_content_type(self):
        self.assertEqual(Retriever._normalize_content_type({"chunk_type": "heading_table"}), "table")
        self.assertEqual(Retriever._normalize_content_type({"has_chart": True}), "chart")
        self.assertEqual(Retriever._normalize_content_type({"page_type": "scanned_ocr"}), "ocr")
        self.assertEqual(Retriever._normalize_content_type({"chunk_type": "paragraph"}), "text")

    @patch("retrieval.retriever.psycopg2.connect")
    def test_execute_lexical_only_query_ranks_full_match_highest(self, mock_connect):
        mock_conn = MagicMock()
        mock_cur = MagicMock()
        row_partial = (
            1,
            json.dumps({
                "filename": "report.pdf",
                "page_number": 10,
                "chunk_type": "paragraph",
                "section_heading": "General Notes",
                "text": "The company holds a strong position in Gujarat.",
                "company_id": "test_co",
            }),
            0.5,
        )
        row_exact = (
            2,
            json.dumps({
                "filename": "report.pdf",
                "page_number": 35,
                "chunk_type": "heading_table",
                "section_heading": "3.1 Scale, Ranking and Market Standing",
                "text": "Scale, Ranking and Market Standing: Ranked 11th among 12 PSBs.",
                "company_id": "test_co",
            }),
            0.5,
        )
        mock_cur.fetchall.return_value = [row_partial, row_exact]
        mock_conn.cursor.return_value = mock_cur
        mock_connect.return_value = mock_conn

        retriever = Retriever()
        results = retriever.execute_lexical_only_query(
            "Scale, Ranking and Market Standing",
            company_id="test_co",
            limit=2,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].page, 35)
        self.assertEqual(results[0].content_type, "table")


if __name__ == "__main__":
    unittest.main()
