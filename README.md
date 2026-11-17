# Intelligent Document Question Answering System using RAG and Large Language Models

This project demonstrates an **end-to-end Retrieval Augmented Generation (RAG) workflow** that lets you upload a **PDF** and ask questions about it. It finds the most relevant passages with **semantic search**, then asks a **local Llama 3 model** to answer **only from those passages**, so private documents never leave your computer.

It follows **industrial best practices** by:

- Keeping the **core pipeline separate from the web app** (`rag_pipeline.py` has no Streamlit code), so every step can be tested and reused
- Using **normalised embeddings with a FAISS inner-product index**, which gives cosine similarity
- Building the vector index **once per uploaded file** and caching it, so typing a question does not re-embed the whole PDF
- Making the LLM **answer only from the retrieved context**, with a fixed refusal sentence when the answer is not in the document
- Showing the **retrieved chunks and their similarity scores**, so every answer can be checked against its source
- **Validating settings** (chunk size, overlap) and turning PDF, Ollama and timeout failures into **clear messages** instead of crashes
- Running the model **locally through Ollama**: no API key, no cost, no data sent to a cloud service
- Covering the pipeline with **automated tests** that need no model download and no running Ollama

---

## Dependencies

Requires **Python 3.9+** and **Ollama**. Install the Python packages before running the project:

```bash
pip install -r requirements.txt
```

or directly:

```bash
pip install streamlit pypdf sentence-transformers faiss-cpu numpy requests
```

Install **[Ollama](https://ollama.com)**, then download the model once:

```bash
ollama pull llama3
```

---

## Input Information

**Input:** any **text-based PDF** (research paper, report, notes, manual). A small example is included: `sample_data/machine_learning_notes.pdf`.

**Settings** (all in `rag_pipeline.py`, and the first three can also be changed from the app sidebar):

| Setting | Default | Meaning |
|---------|---------|---------|
| `CHUNK_SIZE` | 500 characters | Size of each piece of text |
| `CHUNK_OVERLAP` | 100 characters | Text shared by two neighbouring chunks |
| `TOP_K` | 3 | Chunks sent to the LLM with the question |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence Transformer that turns text into vectors |
| `LLM_MODEL_NAME` | `llama3` | Model run by Ollama |
| `REQUEST_TIMEOUT` | 120 seconds | How long to wait for the LLM |

**Things to know about this input:**

- **Scanned PDFs do not work.** The app reads the text layer of the PDF. A PDF that is only a picture of a page has no text, and the app says so instead of failing silently. OCR is not included.
- **Chunks are cut by character count**, not by sentence, so a chunk can start or end in the middle of a sentence. The overlap reduces this problem but does not remove it.
- **Tables and multi-column layouts** may be extracted in a mixed-up order by the PDF reader.

---

## Workflow

### Document Preparation

- Read the text of every page with **pypdf**
- Split the text into **overlapping chunks** (500 characters, 100 shared)

### Indexing

- **Step 1:** `all-MiniLM-L6-v2` turns every chunk into a **384-number vector**
- **Step 2:** vectors are **normalised**, so a larger inner product means closer meaning
- **Step 3:** vectors are stored in a **FAISS `IndexFlatIP`** index (exact search)

### Retrieval

- The question is embedded in the same way
- FAISS returns the **top-k most similar chunks** with their scores

### Generation

- The chunks and the question are placed in a **structured prompt** that tells the model to use only the context
- The prompt is sent to **Llama 3 through the Ollama HTTP API** (`localhost:11434`)
- If the answer is not in the context, the model is told to reply: *"I could not find the answer in the uploaded PDF."*

```text
 PDF upload ──► extract text ──► split into chunks ──► embed chunks ──► FAISS index
                                                                            │
 Question ──► embed question ──► find top-k similar chunks ◄────────────────┘
                                          │
                                          ▼
                         prompt (context + question) ──► Llama 3 (Ollama) ──► answer
```

---

## Running the Project

```bash
streamlit run app.py
```

Then open the address Streamlit prints (usually `http://localhost:8501`), upload a PDF and type a question. The first run downloads the embedding model (about 90 MB) once. Make sure Ollama is running with `llama3` pulled.

**In the app:**

1. Upload a PDF. The app shows the number of characters and chunks.
2. Type a question.
3. Read the **Answer**, then open **Retrieved context** to see which chunks the model was given and how similar each one was.

**Project files:**

```text
intelligent-document-question-answering-rag/
├── app.py                  Streamlit web app
├── rag_pipeline.py         Core RAG functions (no Streamlit code)
├── requirements.txt
├── sample_data/
│   └── machine_learning_notes.pdf
└── tests/
    └── test_pipeline.py    Automated tests
```

---

## Testing

```bash
pip install pytest
python -m pytest -v
```

The tests need **no model download, no FAISS and no Ollama**: the embedding model is replaced by a small word-hashing embedder, the Ollama call by a fake response, and a NumPy index stands in for FAISS when it is not installed. They check:

- chunks overlap, cover the whole text, and bad settings are rejected
- text is extracted from the sample PDF, and an unreadable file gives a clear error
- a question retrieves the right chunk, best match first, and `top_k` larger than the number of chunks is safe
- the prompt contains the context, the question and the refusal rule
- Ollama failures (not running, timeout, HTTP error, unreadable reply) become readable messages

**Last run: 16 passed.**

> These tests check the **pipeline logic**. They do **not** measure how good the real embeddings or Llama 3 answers are.

---

## Limits

- **Answer quality has not been benchmarked.** There is no accuracy number in this README on purpose: it would need a set of questions with known answers, which this project does not include.
- **Answers depend on retrieval.** If the right passage is not in the top-k chunks, the model cannot use it. If the question needs facts from many places in the document, 3 chunks may not be enough. Raise **top-k** in the sidebar.
- **The model can still be wrong.** The prompt asks it to stay inside the context, but a local 8B model does not always obey. Always check the **Retrieved context** panel.
- **No memory between questions.** Each question is answered on its own, with no chat history.
- **One PDF at a time**, held in memory. FAISS `IndexFlatIP` does exact search, which is fine for hundreds of pages but not for millions of chunks.
- **Speed depends on your computer.** Llama 3 runs on your own CPU or GPU, so a slow PC means slow answers.

---

## Author

**Prathmesh Girme**  
GitHub: [@Prathmesh-Girme](https://github.com/Prathmesh-Girme)
