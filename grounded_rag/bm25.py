"""BM25 Okapi, implemented from scratch with numpy (no external search engine)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .text import tokenize


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.tf: list[Counter] = []
        self.doc_len: np.ndarray | None = None

    def fit(self, texts: list[str]) -> "BM25":
        docs = [tokenize(t) for t in texts]
        self.tf = [Counter(d) for d in docs]
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.vocab = {t: i for i, t in enumerate(df)}
        n = len(docs)
        self.idf = np.array([math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in self.vocab])
        return self

    def scores(self, query: str) -> np.ndarray:
        assert self.idf is not None, "call fit() first"
        avg = self.doc_len.mean() or 1.0
        out = np.zeros(len(self.tf))
        for term in set(tokenize(query)):
            idx = self.vocab.get(term)
            if idx is None:
                continue
            tf = np.array([c.get(term, 0) for c in self.tf], dtype=float)
            denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len / avg)
            out += self.idf[idx] * tf * (self.k1 + 1) / np.where(denom == 0, 1, denom)
        return out

    def idf_map(self) -> dict[str, float]:
        return {t: float(self.idf[i]) for t, i in self.vocab.items()}

    def state(self) -> dict:
        return {"k1": self.k1, "b": self.b}
