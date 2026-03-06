import os
import sys
import pytest
import tempfile
from unittest.mock import patch, MagicMock, PropertyMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestor import DocumentIngestor
from src.qa_chain import RAGChain


# ── DocumentIngestor ──────────────────────────────────────────────────────────

class TestDocumentIngestor:

    def test_is_ready_false_when_no_index(self, tmp_path):
        """is_ready() returns False when the chroma dir is absent."""
        with patch("src.ingestor.CHROMA_DIR", str(tmp_path / "chroma_missing")):
            ingestor = DocumentIngestor.__new__(DocumentIngestor)
            ingestor.chroma_dir = str(tmp_path / "chroma_missing")
            assert ingestor.is_ready() is False

    def test_is_ready_true_when_index_exists(self, tmp_path):
        """is_ready() returns True when the chroma dir exists and is non-empty."""
        chroma_dir = tmp_path / "chroma"
        chroma_dir.mkdir()
        (chroma_dir / "chroma.sqlite3").write_text("x")

        ingestor = DocumentIngestor.__new__(DocumentIngestor)
        ingestor.chroma_dir = str(chroma_dir)
        assert ingestor.is_ready() is True

    def test_is_ready_false_when_dir_empty(self, tmp_path):
        """is_ready() returns False when directory exists but is empty."""
        chroma_dir = tmp_path / "chroma"
        chroma_dir.mkdir()

        ingestor = DocumentIngestor.__new__(DocumentIngestor)
        ingestor.chroma_dir = str(chroma_dir)
        assert ingestor.is_ready() is False

    def test_ingest_raises_if_file_not_found(self):
        """ingest() raises FileNotFoundError for non-existent PDFs."""
        with patch("src.ingestor.OpenAIEmbeddings"), \
             patch("src.ingestor.CHROMA_DIR", "/tmp/test_chroma"):
            ingestor = DocumentIngestor()
            with pytest.raises(FileNotFoundError):
                ingestor.ingest("/nonexistent/path/report.pdf")

    @patch("src.ingestor.Chroma")
    @patch("src.ingestor.OpenAIEmbeddings")
    @patch("src.ingestor.PyPDFLoader")
    def test_ingest_returns_chunk_count(self, mock_loader_cls, mock_emb_cls, mock_chroma_cls, tmp_path):
        """ingest() returns the number of text chunks indexed."""
        # create a fake PDF file so the path check passes
        fake_pdf = tmp_path / "report.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")

        # mock loader returning 3 pages
        mock_pages = [MagicMock(page_content="page " * 100, metadata={"source": str(fake_pdf), "page": i}) for i in range(3)]
        mock_loader_cls.return_value.load.return_value = mock_pages
        mock_chroma_cls.from_documents.return_value = MagicMock()

        with patch("src.ingestor.CHROMA_DIR", str(tmp_path / "chroma")):
            ingestor = DocumentIngestor(chunk_size=200, chunk_overlap=20)
            n = ingestor.ingest(str(fake_pdf))

        assert isinstance(n, int)
        assert n >= 3

    def test_clear_removes_directory(self, tmp_path):
        """clear() deletes the chroma directory."""
        import shutil
        chroma_dir = tmp_path / "chroma"
        chroma_dir.mkdir()
        (chroma_dir / "data.db").write_text("x")

        with patch("src.ingestor.OpenAIEmbeddings"), \
             patch("src.ingestor.CHROMA_DIR", str(chroma_dir)):
            ingestor = DocumentIngestor()
            ingestor.chroma_dir = str(chroma_dir)
            ingestor.clear()

        assert not chroma_dir.exists()


# ── RAGChain ──────────────────────────────────────────────────────────────────

class TestRAGChain:

    def _make_chain(self, model="gpt-4o-mini", k=3):
        mock_vs = MagicMock()
        mock_vs.as_retriever.return_value = MagicMock()
        with patch("src.qa_chain.ChatOpenAI"), \
             patch("src.qa_chain.ChatPromptTemplate"):
            return RAGChain(mock_vs, model=model, k=k)

    def test_init_creates_retriever(self):
        """RAGChain sets up a retriever from the vectorstore."""
        mock_vs = MagicMock()
        with patch("src.qa_chain.ChatOpenAI"), \
             patch("src.qa_chain.ChatPromptTemplate"):
            chain = RAGChain(mock_vs, k=4)
        mock_vs.as_retriever.assert_called_once_with(search_kwargs={"k": 4})

    @patch("src.qa_chain.ChatOpenAI")
    @patch("src.qa_chain.ChatPromptTemplate")
    def test_query_returns_answer_and_sources(self, mock_prompt_cls, mock_llm_cls):
        """query() returns a dict with 'answer' (str) and 'sources' (list)."""
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_doc = MagicMock()
        mock_doc.page_content = "relevant content"
        mock_doc.metadata = {"source": "report.pdf", "page": 1}
        mock_retriever.invoke.return_value = [mock_doc]
        mock_vs.as_retriever.return_value = mock_retriever

        mock_llm = MagicMock()
        mock_llm.return_value = MagicMock(content="Test answer.")
        mock_llm_cls.return_value = mock_llm

        chain = RAGChain(mock_vs, k=2)
        # directly mock the internal chain call
        chain.chain = MagicMock(return_value="Test answer.")

        result = chain.query("What are the risks?")

        assert "answer" in result
        assert "sources" in result
        assert isinstance(result["sources"], list)

    @patch("src.qa_chain.ChatOpenAI")
    @patch("src.qa_chain.ChatPromptTemplate")
    def test_query_deduplicates_sources(self, mock_prompt_cls, mock_llm_cls):
        """query() deduplicates sources so each (source, page) appears once."""
        mock_vs = MagicMock()
        mock_retriever = MagicMock()

        # two docs with identical metadata
        mock_doc = MagicMock()
        mock_doc.page_content = "content"
        mock_doc.metadata = {"source": "report.pdf", "page": 2}
        mock_retriever.invoke.return_value = [mock_doc, mock_doc]
        mock_vs.as_retriever.return_value = mock_retriever

        chain = RAGChain(mock_vs, k=2)
        chain.chain = MagicMock(return_value="Some answer.")

        result = chain.query("Summarize risks.")
        sources = result["sources"]
        unique = {(s["source"], s["page"]) for s in sources}
        assert len(sources) == len(unique), "Duplicate sources found"
