import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from src.ingestor import DocumentIngestor
from src.qa_chain import RAGChain

load_dotenv()

st.set_page_config(
    page_title="RAG Document Intelligence",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG Document Intelligence")
st.markdown("Upload PDF documents and ask questions in natural language. Get precise answers with source citations.")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.header("Configuration")

api_key = st.sidebar.text_input(
    "OpenAI API Key", type="password",
    value=os.getenv("OPENAI_API_KEY", ""),
    help="Required to embed documents and generate answers."
)
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key
else:
    st.sidebar.warning("Enter your OpenAI API Key to continue.")

model = st.sidebar.selectbox("Answer Model", ["gpt-4o-mini", "gpt-4o"])
k     = st.sidebar.slider("Retrieved chunks (k)", min_value=3, max_value=10, value=5,
                          help="Number of document chunks used as context for each answer.")

st.sidebar.divider()
if st.sidebar.button("🗑️ Clear Index"):
    DocumentIngestor().clear()
    st.sidebar.success("Index cleared.")
    st.session_state.pop("indexed", None)

# ── Step 1: Upload & Index ─────────────────────────────────────────────────────
st.subheader("Step 1 — Upload Documents")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    if st.button("⚙️ Index Documents", disabled=not api_key):
        ingestor     = DocumentIngestor()
        ingestor.clear()
        total_chunks = 0

        with st.spinner("Chunking and embedding documents..."):
            progress = st.progress(0)
            for i, f in enumerate(uploaded_files):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(f.read())
                    tmp_path = tmp.name
                try:
                    chunks       = ingestor.ingest(tmp_path)
                    total_chunks += chunks
                finally:
                    os.unlink(tmp_path)
                progress.progress((i + 1) / len(uploaded_files))

        st.session_state["indexed"] = True
        st.success(f"✅ Indexed **{len(uploaded_files)}** document(s) → **{total_chunks}** chunks stored.")

# ── Step 2: Ask a Question ─────────────────────────────────────────────────────
st.subheader("Step 2 — Ask a Question")

ingestor = DocumentIngestor()
if not ingestor.is_ready():
    st.info("Please upload and index at least one document first.")
else:
    question = st.text_input("Your question", placeholder="e.g. What are the key risks mentioned in the report?")

    if st.button("🔍 Get Answer", disabled=not api_key or not question):
        with st.spinner("Retrieving context and generating answer..."):
            vs     = ingestor.get_vectorstore()
            chain  = RAGChain(vs, model=model, k=k)
            result = chain.query(question)

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### Answer")
            st.write(result["answer"])

        with col2:
            st.markdown("### Sources")
            if result["sources"]:
                for s in result["sources"]:
                    st.markdown(f"- **{s['source']}** — Page {s['page']}")
            else:
                st.write("No sources found.")
