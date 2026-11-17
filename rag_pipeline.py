########################################################
# Intelligent Document Question Answering System using RAG and Large Language Models - core pipeline
#
# Steps : PDF text -> chunks -> embeddings -> FAISS index
#         -> top-k retrieval -> prompt -> local LLM (Ollama)
#
# This file has no Streamlit code on purpose, so every step can be
# tested and reused without the web app.
########################################################
import numpy as np
import requests

########################################################
# Settings (one place, so the app and the tests use the same values)
########################################################
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "llama3"
OLLAMA_URL = "http://localhost:11434/api/generate"
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 100       # characters shared by two neighbouring chunks
TOP_K = 3                 # chunks sent to the LLM
REQUEST_TIMEOUT = 120     # seconds to wait for the LLM
NOT_FOUND_MESSAGE = "I could not find the answer in the uploaded PDF."


########################################################
# Function name : extract_text_from_pdf
# Description   : Read the text of every page of a PDF
# Input         : Path or file object of a PDF
# Output        : Text as one string (pages joined by a new line)
# Author        : Prathmesh Girme
########################################################
def extract_text_from_pdf(pdf_file):
    """Return the readable text of a PDF. Raises ValueError if it cannot be read."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(pdf_file)
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as error:
        raise ValueError(f"Could not read the PDF: {error}") from error

    return "\n".join(page for page in pages if page.strip())


########################################################
# Function name : split_text_into_chunks
# Description   : Cut a long text into overlapping pieces
# Input         : Text, chunk size, overlap (both in characters)
# Output        : List of non-empty chunks
# Author        : Prathmesh Girme
########################################################
def split_text_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Overlap keeps a sentence that falls on a boundary readable in both chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break          # the last chunk already reaches the end of the text
    return chunks


########################################################
# Function name : load_embedding_model
# Description   : Load the Sentence Transformer model
# Input         : Model name
# Output        : SentenceTransformer object
# Author        : Prathmesh Girme
########################################################
def load_embedding_model(model_name=EMBEDDING_MODEL_NAME):
    # Imported here so the rest of the file works without the heavy library
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


########################################################
# Function name : create_vector_database
# Description   : Embed all chunks and store them in a FAISS index
# Input         : List of chunks, embedding model
# Output        : FAISS index
# Author        : Prathmesh Girme
########################################################
def create_vector_database(chunks, embedding_model):
    """Vectors are normalised, so the inner product equals cosine similarity."""
    import faiss

    if not chunks:
        raise ValueError("There are no chunks to index")

    embeddings = embedding_model.encode(chunks, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


########################################################
# Function name : search_relevant_chunks
# Description   : Find the chunks closest in meaning to the question
# Input         : Question, chunks, FAISS index, embedding model, top_k
# Output        : List of (chunk, similarity score), best match first
# Author        : Prathmesh Girme
########################################################
def search_relevant_chunks(question, chunks, index, embedding_model, top_k=TOP_K):
    question_vector = embedding_model.encode([question], normalize_embeddings=True)
    question_vector = np.asarray(question_vector, dtype="float32")

    top_k = max(1, min(top_k, len(chunks)))
    scores, positions = index.search(question_vector, top_k)

    results = []
    for position, score in zip(positions[0], scores[0]):
        if 0 <= position < len(chunks):      # FAISS returns -1 when it has no match
            results.append((chunks[position], float(score)))
    return results


########################################################
# Function name : build_prompt
# Description   : Combine the retrieved context and the question
# Input         : Question, context text
# Output        : Prompt string
# Author        : Prathmesh Girme
########################################################
def build_prompt(question, context):
    return f"""You are a document question answering assistant.

Instructions:
1. Answer only from the given context.
2. Do not use outside knowledge.
3. If the answer is not in the context, say exactly:
   "{NOT_FOUND_MESSAGE}"
4. Keep the answer clear and short. Use bullet points when it helps.

Context:
{context}

Question:
{question}

Answer:
"""


########################################################
# Function name : ask_llm
# Description   : Send the prompt to a local LLM through Ollama
# Input         : Question, context, model name, Ollama URL
# Output        : Answer text, or a clear error message
# Author        : Prathmesh Girme
########################################################
def ask_llm(question, context, model_name=LLM_MODEL_NAME, url=OLLAMA_URL):
    payload = {
        "model": model_name,
        "prompt": build_prompt(question, context),
        "stream": False,
    }

    try:
        response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()["response"].strip()
    except requests.exceptions.ConnectionError:
        return f"Ollama is not running. Start it and run: ollama pull {model_name}"
    except requests.exceptions.Timeout:
        return f"The model did not answer within {REQUEST_TIMEOUT} seconds."
    except requests.exceptions.HTTPError as error:
        return f"Ollama returned an error: {error} (is the model '{model_name}' pulled?)"
    except (KeyError, ValueError):
        return "Ollama sent a reply this app could not read."
