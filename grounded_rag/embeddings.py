"""Pluggable embedders. All return L2-normalised float32 matrices.

- HashingEmbedder: offline, dependency-light baseline (TF-IDF over character n-grams). Robust to typos,
  accents and inflections; used in tests and CI.
- SentenceTransformerEmbedder: real dense embeddings (e.g. intfloat/multilingual-e5-small) when installed.
- OpenAICompatibleEmbedder: any /v1/embeddings endpoint (vLLM, Ollama, TEI, OpenAI, Mistral...).
- CachedEmbedder: wraps a real embedder with an on-disk cache keyed by (model, prefix, text) hash, so a corpus
  is embedded once and re-indexing after a config change costs nothing.

E5-family models expect "query: " / "passage: " prefixes; they are configurable (empty strings for models that
do not use them, e.g. most OpenAI-style APIs).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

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

    def fit(self, texts: list[str]) -> HashingEmbedder:
        self._tfidf.fit(self._vec.transform(texts))
        self._fitted = True
        return self

    def encode(self, texts: list[str], is_query: bool = False):
        if not self._fitted:
            self.fit(texts)
        # Sparse, already L2-normalised by TfidfTransformer: cosine = dot product.
        return self._tfidf.transform(self._vec.transform(texts))


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "intfloat/multilingual-e5-small", query_prefix="query: ", passage_prefix="passage: ",
                 device: str | None = None, batch_size: int = 32):
        from sentence_transformers import (
            SentenceTransformer,  # optional dependency, lazy import
        )

        self.name = model
        self._model = SentenceTransformer(model, device=device)
        self.qp, self.pp, self.batch_size = query_prefix, passage_prefix, batch_size

    def fit(self, texts):
        return self

    def raw_encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=False)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = self.qp if is_query else self.pp
        return _normalise(self.raw_encode([prefix + t for t in texts]))


class OpenAICompatibleEmbedder:
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1", api_key: str = "EMPTY",
                 query_prefix: str = "", passage_prefix: str = ""):
        self.name, self.base_url, self._api_key = model, base_url.rstrip("/"), api_key
        self.qp, self.pp = query_prefix, passage_prefix

    def __repr__(self) -> str:  # never print the key
        return f"OpenAICompatibleEmbedder(model={self.name!r}, base_url={self.base_url!r})"

    def fit(self, texts):
        return self

    def raw_encode(self, texts: list[str]) -> np.ndarray:
        import requests

        out = []
        for i in range(0, len(texts), 64):
            r = requests.post(f"{self.base_url}/embeddings", json={"model": self.name, "input": texts[i:i + 64]},
                              headers={"Authorization": f"Bearer {self._api_key}"}, timeout=120)
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return np.array(out, dtype=np.float32)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = self.qp if is_query else self.pp
        return _normalise(self.raw_encode([prefix + t for t in texts]))


class CachedEmbedder:
    """On-disk cache in front of an embedder exposing ``raw_encode`` + ``qp``/``pp`` prefixes.

    One ``.npy`` file per text, named by sha1(model, prefixed text): safe to share between corpora and configs.
    """

    def __init__(self, inner, cache_dir: str | Path = ".cache/embeddings"):
        self.inner, self.name = inner, inner.name
        self.dir = Path(cache_dir) / hashlib.sha1(inner.name.encode()).hexdigest()[:12]
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0

    def fit(self, texts):
        return self

    def _path(self, text: str) -> Path:
        return self.dir / (hashlib.sha1(text.encode("utf-8")).hexdigest() + ".npy")

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = self.inner.qp if is_query else self.inner.pp
        full = [prefix + t for t in texts]
        vecs: list = [None] * len(full)
        todo = []
        for i, t in enumerate(full):
            p = self._path(t)
            if p.exists():
                vecs[i] = np.load(p)
                self.hits += 1
            else:
                todo.append(i)
        if todo:
            self.misses += len(todo)
            new = self.inner.raw_encode([full[i] for i in todo])
            for i, v in zip(todo, new):
                v = np.asarray(v, dtype=np.float32)
                np.save(self._path(full[i]), v)
                vecs[i] = v
        return _normalise(np.vstack(vecs)) if vecs else np.zeros((0, 1), np.float32)


def _api_key(cfg: dict, default_env: str | None = None) -> str:
    """Key from ``api_key`` or from the env var named by ``api_key_env`` (preferred: keys stay out of YAML)."""
    env = cfg.get("api_key_env", default_env)
    if env and os.environ.get(env):
        return os.environ[env]
    return cfg.get("api_key", "EMPTY")


def make_embedder(cfg: dict):
    kind = cfg.get("kind", "hashing")
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "sentence-transformers":
        emb = SentenceTransformerEmbedder(cfg.get("model", "intfloat/multilingual-e5-small"),
                                          cfg.get("query_prefix", "query: "), cfg.get("passage_prefix", "passage: "),
                                          cfg.get("device"), cfg.get("batch_size", 32))
    elif kind in {"openai", "mistral"}:
        if kind == "mistral":
            cfg = {"model": "mistral-embed", "base_url": "https://api.mistral.ai/v1", "api_key_env": "MISTRAL_API_KEY",
                   **cfg}
        emb = OpenAICompatibleEmbedder(cfg["model"], cfg.get("base_url", "http://localhost:8000/v1"), _api_key(cfg),
                                       cfg.get("query_prefix", ""), cfg.get("passage_prefix", ""))
    else:
        raise ValueError(f"unknown embedder kind: {kind}")
    cache = cfg.get("cache_dir", ".cache/embeddings")
    return CachedEmbedder(emb, cache) if cache else emb
