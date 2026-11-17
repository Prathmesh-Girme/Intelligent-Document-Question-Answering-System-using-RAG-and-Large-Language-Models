########################################################
# Intelligent Document Question Answering System using RAG and Large Language Models - Streamlit app
#
# Run with :  streamlit run app.py
# Author   : Prathmesh Girme
########################################################
import hashlib

import streamlit as st

import rag_pipeline as rag

st.set_page_config(page_title="Intelligent Document QA System (RAG)", page_icon="📘", layout="wide")


########################################################
# Function name : get_embedding_model
# Description   : Load the embedding model once and keep it in memory
# Author        : Prathmesh Girme
########################################################
@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embedding_model():
    return rag.load_embedding_model()


########################################################
# Function name : prepare_document
# Description   : Extract, chunk and index a PDF only when a new file is uploaded
# Input         : Uploaded file, chunk size, overlap
# Output        : Dictionary with text, chunks and the FAISS index
# Author        : Prathmesh Girme
########################################################
def prepare_document(uploaded_file, chunk_size, overlap):
    data = uploaded_file.getvalue()
    key = (hashlib.md5(data).hexdigest(), chunk_size, overlap)

    # Streamlit reruns the script on every keystroke, so the index is cached
    if st.session_state.get("doc_key") != key:
        text = rag.extract_text_from_pdf(uploaded_file)
        chunks = rag.split_text_into_chunks(text, chunk_size, overlap)
        index = rag.create_vector_database(chunks, get_embedding_model()) if chunks else None
        st.session_state["doc_key"] = key
        st.session_state["doc"] = {"text": text, "chunks": chunks, "index": index}
    return st.session_state["doc"]


st.title("Intelligent Document Question Answering System using RAG and Large Language Models")
st.caption("Upload a PDF and ask questions. Answers come from the document only, "
           "using local embeddings, FAISS and Llama 3 through Ollama.")

with st.sidebar:
    st.header("Settings")
    chunk_size = st.slider("Chunk size (characters)", 200, 1500, rag.CHUNK_SIZE, step=50)
    overlap = st.slider("Chunk overlap (characters)", 0, 300, rag.CHUNK_OVERLAP, step=10)
    top_k = st.slider("Chunks sent to the LLM (top-k)", 1, 8, rag.TOP_K)
    st.divider()
    st.markdown("**Before you start**")
    st.code(f"ollama pull {rag.LLM_MODEL_NAME}", language="bash")

tab_ask, tab_flow = st.tabs(["Ask a question", "How it works"])

with tab_ask:
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        if overlap >= chunk_size:
            st.error("Overlap must be smaller than the chunk size.")
            st.stop()

        try:
            with st.spinner("Reading the PDF and building the vector index..."):
                doc = prepare_document(uploaded_file, chunk_size, overlap)
        except ValueError as error:
            st.error(str(error))
            st.stop()

        if not doc["chunks"]:
            st.error("No readable text found. Scanned PDFs need OCR, which this app does not do.")
            st.stop()

        col1, col2, col3 = st.columns(3)
        col1.metric("Characters", f"{len(doc['text']):,}")
        col2.metric("Chunks", len(doc["chunks"]))
        col3.metric("Chunk size", f"{chunk_size} chars")

        question = st.text_input("Ask a question about this document")

        if question:
            with st.spinner("Searching the document..."):
                hits = rag.search_relevant_chunks(
                    question, doc["chunks"], doc["index"], get_embedding_model(), top_k
                )
            context = "\n\n".join(chunk for chunk, _ in hits)

            with st.spinner("Generating the answer with the local LLM..."):
                answer = rag.ask_llm(question, context)

            st.subheader("Answer")
            st.write(answer)

            with st.expander("Retrieved context (what the LLM was given)"):
                for number, (chunk, score) in enumerate(hits, start=1):
                    st.markdown(f"**Chunk {number}** - similarity {score:.2f}")
                    st.text(chunk)

with tab_flow:
    st.code(
        "PDF upload -> extract text -> split into chunks -> embed chunks\n"
        "-> store in FAISS -> embed the question -> find top-k similar chunks\n"
        "-> build prompt (context + question) -> Llama 3 -> answer",
        language="text",
    )
