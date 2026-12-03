"""Hybrid retrieval: BM25 + embeddings, fused with Reciprocal Rank Fusion (RRF).

BM25 nails exact identifiers (error codes, part numbers, parameter names); embeddings catch paraphrases.
RRF combines ranks rather than raw scores, so the two scales never need calibrating against each other.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .ingest import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25: float
    dense: float


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """rankings: arrays of document indices, best first. Returns fused scores per document index."""
    n = max(int(r.max()) for r in rankings) + 1
    fused = np.zeros(n)
    for ranking in rankings:
        fused[ranking] += 1.0 / (k + np.arange(1, len(ranking) + 1))
    return fused


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder, mode: str = "hybrid", rrf_k: int = 60):
        assert mode in {"bm25", "dense", "hybrid"}
        self.chunks, self.embedder, self.mode, self.rrf_k = chunks, embedder, mode, rrf_k
        texts = [c.text for c in chunks]
        self.bm25 = BM25().fit(texts)
        self.embedder.fit(texts)
        self.matrix = self.embedder.encode(texts)

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query], is_query=True)
        s = self.matrix @ q.T
        s = s.toarray() if hasattr(s, "toarray") else np.asarray(s)
        return s.ravel()

    def search(self, query: str, k: int = 5) -> list[Hit]:
        bm = self.bm25.scores(query)
        de = self._dense_scores(query)
        if self.mode == "bm25":
            final = bm
        elif self.mode == "dense":
            final = de
        else:
            final = rrf([np.argsort(-bm), np.argsort(-de)], self.rrf_k)
            final = np.where((bm > 0) | (de > 0), final, 0.0)
        order = np.argsort(-final)[:k]
        return [Hit(self.chunks[i], float(final[i]), float(bm[i]), float(de[i])) for i in order if final[i] > 0]
