"""Shared fakes: no test downloads a model or calls a network service."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from grounded_rag.text import tokenize


class FakeEmbedder:
    """Deterministic 'dense' embedder: bag of stemmed tokens hashed into 64 dimensions (+ prefixes like E5)."""

    name = "fake-hash-64"

    def __init__(self, dim: int = 64):
        self.dim, self.qp, self.pp, self.calls = dim, "query: ", "passage: ", 0

    def fit(self, texts):
        return self

    def raw_encode(self, texts):
        self.calls += len(texts)
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t.removeprefix("query: ").removeprefix("passage: ")):
                m[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return m

    def encode(self, texts, is_query=False):
        m = self.raw_encode(texts)
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


class FakeReranker:
    """Scores (query, passage) by the number of query tokens in the passage, with an optional favourite boost."""

    name = "fake-reranker"

    def __init__(self, favourite: str | None = None):
        self.favourite = favourite

    def score(self, query, passages):
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) + (10.0 if self.favourite and self.favourite in p else 0.0)
                for p in passages]


class FakeChatLLM:
    """Scripted chat model: returns the queued outputs in order (str), records the messages it received."""

    name = "fake-chat"

    def __init__(self, *outputs):
        self.outputs, self.seen = list(outputs), []
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5}

    def chat(self, messages, json_schema=None, stream=False, on_token=None, temperature=None):
        self.seen.append(messages)
        out = self.outputs.pop(0) if self.outputs else ""
        if on_token:
            for part in out.split(" "):
                on_token(part + " ")
        return out

    def complete(self, question, passages, feedback=None, on_token=None):
        return self.chat([{"role": "user", "content": question}], on_token=on_token)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


def answer_json(answerable=True, answer="", citations=()):
    return json.dumps({"answerable": answerable, "answer": answer,
                       "citations": [{"source": s, "quote": q} for s, q in citations]}, ensure_ascii=False)
