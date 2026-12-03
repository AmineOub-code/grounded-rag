"""Pluggable embedders. All return L2-normalised float32 matrices.

- HashingEmbedder: offline, dependency-light baseline (TF-IDF over character n-grams). Robust to typos,
  accents and inflections; used in tests and CI.
- SentenceTransformerEmbedder: real dense embeddings (e.g. intfloat/multilingual-e5-small) when installed.
- OpenAICompatibleEmbedder: any /v1/embeddings endpoint (vLLM, Ollama, TEI, OpenAI...).
"""
from __future__ import annotations

import numpy as np

from .text import fold


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


class HashingEmbedder:
    name = "hashing-char-ngrams"

    def __init__(self, n_features: int = 2**18, ngram_range=(3, 5)):
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

        self._vec = HashingVectorizer(analyzer="char_wb", ngram_range=ngram_range, n_features=n_features,
                                      alternate_sign=False, norm=None, preprocessor=fold)
        self._tfidf = TfidfTransformer(sublinear_tf=True)
        self._fitted = False

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        self._tfidf.fit(self._vec.transform(texts))
        self._fitted = True
        return self

    def encode(self, texts: list[str], is_query: bool = False):
        if not self._fitted:
            self.fit(texts)
        # Sparse, already L2-normalised by TfidfTransformer: cosine = dot product.
        return self._tfidf.transform(self._vec.transform(texts))


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "intfloat/multilingual-e5-small", query_prefix="query: ", passage_prefix="passage: "):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = model
        self._model = SentenceTransformer(model)
        self.qp, self.pp = query_prefix, passage_prefix

    def fit(self, texts):
        return self

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = self.qp if is_query else self.pp
        return _normalise(self._model.encode([prefix + t for t in texts], batch_size=32, show_progress_bar=False))


class OpenAICompatibleEmbedder:
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1", api_key: str = "EMPTY"):
        self.name, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key

    def fit(self, texts):
        return self

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        import requests

        r = requests.post(f"{self.base_url}/embeddings", json={"model": self.name, "input": texts},
                          headers={"Authorization": f"Bearer {self.api_key}"}, timeout=120)
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return _normalise(np.array([d["embedding"] for d in data]))


def make_embedder(cfg: dict):
    kind = cfg.get("kind", "hashing")
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(cfg["model"])
    if kind == "openai":
        return OpenAICompatibleEmbedder(cfg["model"], cfg.get("base_url", "http://localhost:8000/v1"), cfg.get("api_key", "EMPTY"))
    raise ValueError(f"unknown embedder kind: {kind}")
