"""Tests for rag_pipeline.py.

They run without Streamlit, Ollama or a model download:
- the embedding model is replaced by a small word-hashing embedder
- FAISS is replaced by a numpy index when the real library is not installed
- the Ollama call is replaced by a fake response
Run with:  python -m pytest -v
"""
import os
import sys
import types
import zlib

import numpy as np
import pytest
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rag_pipeline as rag

SAMPLE_PDF = os.path.join(os.path.dirname(__file__), "..", "sample_data", "machine_learning_notes.pdf")


class WordHashEmbedder:
    """Tiny stand-in for SentenceTransformer: texts sharing words get similar vectors."""
    DIM = 256

    def encode(self, texts, normalize_embeddings=False):
        out = np.zeros((len(texts), self.DIM), dtype="float32")
        for row, text in enumerate(texts):
            for word in text.lower().replace(".", " ").replace(",", " ").split():
                out[row, zlib.crc32(word.encode()) % self.DIM] += 1
        if normalize_embeddings:
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out


class NumpyIndexFlatIP:
    """Same behaviour as faiss.IndexFlatIP, used only when faiss is missing."""
    def __init__(self, dim):
        self.vectors = np.zeros((0, dim), dtype="float32")

    def add(self, vectors):
        self.vectors = np.vstack([self.vectors, vectors])

    def search(self, queries, k):
        scores = queries @ self.vectors.T
        positions = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, positions, axis=1), positions


@pytest.fixture(autouse=True)
def faiss_available(monkeypatch):
    try:
        import faiss  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "faiss", types.SimpleNamespace(IndexFlatIP=NumpyIndexFlatIP))


# ---------- chunking ----------
def test_chunks_overlap_and_cover_the_whole_text():
    text = "abcdefghij" * 100            # 1000 characters
    chunks = rag.split_text_into_chunks(text, chunk_size=300, overlap=100)
    assert all(len(c) <= 300 for c in chunks)
    assert chunks[0][-100:] == chunks[1][:100]          # neighbours share the overlap
    assert chunks[-1].endswith(text[-10:])              # nothing is lost at the end


def test_short_text_gives_one_chunk_and_empty_text_gives_none():
    assert rag.split_text_into_chunks("hello", 500, 100) == ["hello"]
    assert rag.split_text_into_chunks("   ", 500, 100) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_bad_chunk_settings_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        rag.split_text_into_chunks("some text", size, overlap)


# ---------- PDF ----------
def test_pdf_text_is_extracted():
    text = rag.extract_text_from_pdf(SAMPLE_PDF)
    assert "Overfitting" in text and "embedding" in text.lower()


def test_unreadable_pdf_raises_value_error(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(ValueError):
        rag.extract_text_from_pdf(str(bad))


# ---------- retrieval ----------
def test_question_finds_the_right_chunk():
    chunks = rag.split_text_into_chunks(rag.extract_text_from_pdf(SAMPLE_PDF), 300, 50)
    model = WordHashEmbedder()
    index = rag.create_vector_database(chunks, model)
    hits = rag.search_relevant_chunks("What does an LSTM handle in sequences?", chunks, index, model, top_k=2)
    assert "LSTM" in hits[0][0]
    assert hits[0][1] >= hits[1][1]                      # best match first


def test_top_k_larger_than_chunk_count_is_safe():
    chunks = ["alpha beta", "gamma delta"]
    model = WordHashEmbedder()
    index = rag.create_vector_database(chunks, model)
    assert len(rag.search_relevant_chunks("alpha", chunks, index, model, top_k=10)) == 2


def test_no_chunks_cannot_be_indexed():
    with pytest.raises(ValueError):
        rag.create_vector_database([], WordHashEmbedder())


# ---------- prompt and LLM ----------
def test_prompt_contains_context_question_and_refusal_rule():
    prompt = rag.build_prompt("Why?", "Because.")
    assert "Because." in prompt and "Why?" in prompt and rag.NOT_FOUND_MESSAGE in prompt


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.exceptions.HTTPError(f"{self.status} error")

    def json(self):
        return self.payload


def test_llm_answer_is_returned(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json=json, timeout=timeout)
        return FakeResponse({"response": "  42  "})

    monkeypatch.setattr(rag.requests, "post", fake_post)
    assert rag.ask_llm("q", "c") == "42"
    assert sent["json"]["model"] == "llama3" and sent["json"]["stream"] is False
    assert sent["timeout"] == rag.REQUEST_TIMEOUT


@pytest.mark.parametrize("error,expected", [
    (requests.exceptions.ConnectionError(), "not running"),
    (requests.exceptions.Timeout(), "did not answer"),
])
def test_llm_failures_give_readable_messages(monkeypatch, error, expected):
    def fake_post(*args, **kwargs):
        raise error
    monkeypatch.setattr(rag.requests, "post", fake_post)
    assert expected in rag.ask_llm("q", "c")


def test_llm_http_error_and_bad_reply(monkeypatch):
    monkeypatch.setattr(rag.requests, "post", lambda *a, **k: FakeResponse({}, status=404))
    assert "Ollama returned an error" in rag.ask_llm("q", "c")
    monkeypatch.setattr(rag.requests, "post", lambda *a, **k: FakeResponse({"oops": 1}))
    assert "could not read" in rag.ask_llm("q", "c")
