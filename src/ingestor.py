import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_DIR = "data/chroma"
COLLECTION  = "documents"


class DocumentIngestor:
    """
    Loads PDF files, splits them into chunks, embeds with OpenAI,
    and stores the vectors in a persistent ChromaDB collection.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    def ingest(self, pdf_path: str) -> int:
        """
        Index a PDF file into ChromaDB.
        Returns the number of chunks stored.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"File not found: {pdf_path}")

        loader = PyPDFLoader(pdf_path)
        docs    = loader.load()
        chunks  = self.splitter.split_documents(docs)

        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
            collection_name=COLLECTION
        )
        vectorstore.add_documents(chunks)
        return len(chunks)

    def get_vectorstore(self) -> Chroma:
        """Return the existing ChromaDB collection for querying."""
        return Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
            collection_name=COLLECTION
        )

    def is_ready(self) -> bool:
        """Check whether the index exists and contains documents."""
        return os.path.exists(CHROMA_DIR)

    def clear(self) -> None:
        """Delete the entire ChromaDB index."""
        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR)
