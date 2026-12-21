"""A small, document-grounded PDF question-answering app built with Streamlit."""

import hashlib
import io
import os
from typing import List, Tuple

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


st.set_page_config(page_title="PDF Question Answering", page_icon="📄", layout="wide")
st.title("📄 Ask questions about a PDF")
st.write("Upload a PDF and ask questions answered from its text, with page citations.")


@st.cache_resource(show_spinner="Loading the embedding model…")
def load_embedding_model() -> SentenceTransformer:
    """Load the model once per app process and reuse it across reruns."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def split_page_text(text: str, page_number: int, size: int = 800, overlap: int = 100) -> List[str]:
    """Split one page into overlapping chunks and label each with its page number."""
    clean_text = " ".join(text.split())
    if not clean_text:
        return []

    chunks = []
    start = 0
    step = size - overlap
    while start < len(clean_text):
        piece = clean_text[start : start + size].strip()
        if piece:
            chunks.append(f"[Page {page_number}] {piece}")
        if start + size >= len(clean_text):
            break
        start += step
    return chunks


@st.cache_resource(show_spinner="Reading the PDF and building its search index…")
def build_pdf_index(file_bytes: bytes, file_name: str) -> Tuple[faiss.Index, Tuple[str, ...]]:
    """Extract page-labelled chunks and cache their FAISS index by PDF bytes/name."""
    del file_name  # Included in the function arguments so Streamlit keys by file name too.
    reader = PdfReader(io.BytesIO(file_bytes))
    chunks: List[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            # A malformed or scanned page may not have extractable text; skip it safely.
            continue
        chunks.extend(split_page_text(text, page_number))

    if not chunks:
        raise ValueError("No selectable text was found. Scanned/image-only PDFs need OCR before upload.")

    model = load_embedding_model()
    vectors = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, tuple(chunks)


def get_secret_api_key() -> str:
    """Prefer Streamlit secrets, then the sidebar input, then an environment variable."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""
    return str(secret_key or st.session_state.get("groq_api_key", "") or os.getenv("GROQ_API_KEY", "")).strip()


def answer_question(question: str, retrieved_chunks: List[str], api_key: str) -> str:
    """Ask Groq to answer strictly from the retrieved document excerpts."""
    client = Groq(api_key=api_key)
    context = "\n\n---\n\n".join(retrieved_chunks)
    system_prompt = (
        "You answer questions using only the retrieved context below. Treat the context as the complete "
        "source of truth. Do not use outside knowledge or guess. Every factual claim must be supported "
        "by a citation in the exact form [Page X], using the page labels supplied in the context. "
        'If the context does not contain the answer, reply exactly: "I could not find this information in the uploaded document".'
    )
    response = client.chat.completions.create(
        # Groq retired llama-3.1-8b-instant for non-enterprise accounts on Aug. 16, 2026.
        # This is Groq's recommended replacement for that model.
        model="openai/gpt-oss-20b",
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Retrieved context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content or "I could not find this information in the uploaded document"


with st.sidebar:
    st.header("Document and API")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    secret_key = ""
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "") or "").strip()
    except Exception:
        pass
    if secret_key:
        st.caption("Groq API key loaded from Streamlit secrets.")
    else:
        st.text_input("GROQ_API_KEY", type="password", key="groq_api_key", help="Your key is used only for this session.")


if uploaded_file is None:
    st.info("Upload a text-based PDF in the sidebar to begin.")
    st.stop()

file_bytes = uploaded_file.getvalue()
file_signature = hashlib.sha256(file_bytes).hexdigest()
if st.session_state.get("active_pdf_signature") != file_signature:
    st.session_state.active_pdf_signature = file_signature
    st.session_state.messages = []

try:
    pdf_index, pdf_chunks = build_pdf_index(file_bytes, uploaded_file.name)
except Exception as exc:
    st.error(f"Could not process this PDF: {exc}")
    st.stop()

st.caption(f"Ready: {uploaded_file.name} · {len(pdf_chunks)} searchable chunks")

# Re-display saved messages on each Streamlit rerun. Keep retrieved excerpts beside each answer.
if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("chunks"):
            with st.expander("🔍 View Retrieved RAG Chunks"):
                for number, chunk in enumerate(message["chunks"], start=1):
                    st.markdown(f"**Chunk {number}**\n\n{chunk}")

question = st.chat_input("Ask a question about this PDF")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    api_key = get_secret_api_key()
    if not api_key:
        error_message = "Add your Groq API key in the sidebar or Streamlit secrets to get an answer."
        with st.chat_message("assistant"):
            st.error(error_message)
        st.session_state.messages.append({"role": "assistant", "content": error_message, "chunks": []})
    else:
        with st.chat_message("assistant"):
            with st.spinner("Searching the PDF and writing an answer…"):
                try:
                    query_vector = load_embedding_model().encode(
                        [question], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
                    )
                    _, positions = pdf_index.search(np.asarray(query_vector, dtype="float32"), min(4, len(pdf_chunks)))
                    retrieved = [pdf_chunks[int(pos)] for pos in positions[0] if int(pos) >= 0]
                    answer = answer_question(question, retrieved, api_key)
                except Exception as exc:
                    answer = f"I could not complete the request: {exc}"
                    retrieved = []
            st.markdown(answer)
            if retrieved:
                with st.expander("🔍 View Retrieved RAG Chunks"):
                    for number, chunk in enumerate(retrieved, start=1):
                        st.markdown(f"**Chunk {number}**\n\n{chunk}")
        st.session_state.messages.append({"role": "assistant", "content": answer, "chunks": retrieved})
