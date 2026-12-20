"""Retrieval: BM25, dense embeddings, or both fused; optional MMR diversification and metadata filters.

BM25 nails exact identifiers (error codes, part numbers, names); embeddings catch paraphrases. Two fusions:

- ``rrf`` (Reciprocal Rank Fusion, default): combines ranks, so the two score scales never need calibrating.
- ``weighted``: ``alpha * dense + (1 - alpha) * bm25`` after min-max normalisation of each score list. Lets you
  tune how much each signal counts, at the price of depending on score distributions.

MMR (Maximal Marginal Relevance) re-orders the candidate pool to trade relevance for diversity, so that the top-k
does not contain five near-duplicate windows of the same section.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .filters import mask
from .ingest import Chunk

MODES = ("bm25", "dense", "hybrid")
FUSIONS = ("rrf", "weighted")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25: float
    dense: float
    rerank: float | None = None


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """rankings: arrays of document indices, best first. Returns fused scores per document index."""
    n = max(int(r.max()) for r in rankings) + 1
    fused = np.zeros(n)
    for ranking in rankings:
        fused[ranking] += 1.0 / (k + np.arange(1, len(ranking) + 1))
    return fused


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.zeros_like(x, dtype=float) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def _to_dense_rows(m) -> np.ndarray:
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


def mmr(query_vec, cand_vecs, relevance: np.ndarray, k: int, lam: float = 0.7, sims: np.ndarray | None = None) -> list[int]:
    """Greedy MMR. Returns positions (into the candidate arrays) in selection order.

    score(d) = lam * relevance(d) - (1 - lam) * max_{s in selected} sim(d, s); relevance is min-max normalised.
    ``sims`` (candidate x candidate cosine) can be passed precomputed; otherwise ``cand_vecs @ cand_vecs.T``.
    """
    rel = minmax(np.asarray(relevance, dtype=float))
    if sims is None:
        sims = _to_dense_rows(cand_vecs @ cand_vecs.T)
    n = len(rel)
    max_sim = np.full(n, -np.inf)
    free = np.ones(n, dtype=bool)
    chosen: list[int] = []
    while free.any() and len(chosen) < k:
        score = np.where(np.isfinite(max_sim), lam * rel - (1 - lam) * max_sim, rel)
        score[~free] = -np.inf
        best = int(np.argmax(score))
        chosen.append(best)
        free[best] = False
        max_sim = np.maximum(max_sim, sims[:, best])
    return chosen


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder, mode: str = "hybrid", rrf_k: int = 60,
                 fusion: str = "rrf", alpha: float = 0.5, mmr_lambda: float | None = None, candidates: int = 50):
        assert mode in MODES, f"mode must be one of {MODES}"
        assert fusion in FUSIONS, f"fusion must be one of {FUSIONS}"
        self.chunks, self.embedder, self.mode, self.rrf_k = chunks, embedder, mode, rrf_k
        self.fusion, self.alpha, self.mmr_lambda, self.candidates = fusion, alpha, mmr_lambda, candidates
        texts = [c.text for c in chunks]
        self.bm25 = BM25().fit(texts)
        self.embedder.fit(texts)
        self.matrix = self.embedder.encode(texts)

    # -- scores ---------------------------------------------------------------------------------------------
    def _query_vec(self, query: str, as_passage: bool = False):
        return self.embedder.encode([query], is_query=not as_passage)

    def dense_scores(self, query: str, as_passage: bool = False) -> np.ndarray:
        """Cosine similarity of every chunk with the query (``as_passage`` for HyDE: embed a fake passage)."""
        s = self.matrix @ self._query_vec(query, as_passage).T
        return _to_dense_rows(s).ravel()

    _dense_scores = dense_scores  # v0.1 name

    def fused_scores(self, query: str, mode: str | None = None, dense_query: str | None = None):
        """Returns (final, bm25, dense) score arrays over all chunks. ``dense_query`` overrides the text embedded
        for the dense side (HyDE)."""
        mode = mode or self.mode
        bm = self.bm25.scores(query)
        de = self.dense_scores(dense_query, as_passage=True) if dense_query else self.dense_scores(query)
        if mode == "bm25":
            final = bm
        elif mode == "dense":
            final = de
        elif self.fusion == "weighted":
            final = self.alpha * minmax(de) + (1 - self.alpha) * minmax(bm)
            final = np.where((bm > 0) | (de > 0), final, 0.0)
        else:
            final = rrf([np.argsort(-bm), np.argsort(-de)], self.rrf_k)
            final = np.where((bm > 0) | (de > 0), final, 0.0)
        return final, bm, de

    # -- search ---------------------------------------------------------------------------------------------
    def search(self, query: str, k: int = 5, filters: dict | None = None, mode: str | None = None,
               mmr_lambda: float | None = None, dense_query: str | None = None) -> list[Hit]:
        final, bm, de = self.fused_scores(query, mode, dense_query)
        if filters:
            final = np.where(np.array(mask(self.chunks, filters)), final, 0.0)
        lam = self.mmr_lambda if mmr_lambda is None else mmr_lambda
        if lam is not None and lam < 1.0:
            pool = [i for i in np.argsort(-final)[: max(self.candidates, k)] if final[i] > 0]
            if not pool:
                return []
            sub = self.matrix[pool]
            sims = _to_dense_rows(sub @ sub.T)  # stays sparse-friendly: only pool x pool is densified
            order = [pool[p] for p in mmr(None, None, final[pool], k, lam, sims)]
        else:
            order = [i for i in np.argsort(-final)[:k] if final[i] > 0]
        return [Hit(self.chunks[i], float(final[i]), float(bm[i]), float(de[i])) for i in order]

    def search_many(self, queries: list[str], k: int = 5, filters: dict | None = None,
                    mode: str | None = None) -> list[Hit]:
        """Multi-query retrieval: rank lists of every query variant fused with RRF (first query = original)."""
        lists = [self.search(q, max(k, self.candidates), filters, mode, mmr_lambda=1.0) for q in queries]
        scores: dict[str, float] = {}
        best: dict[str, Hit] = {}
        for hits in lists:
            for rank, h in enumerate(hits, start=1):
                scores[h.chunk.id] = scores.get(h.chunk.id, 0.0) + 1.0 / (self.rrf_k + rank)
                if h.chunk.id not in best:
                    best[h.chunk.id] = h
        ranked = sorted(scores, key=lambda cid: -scores[cid])[:k]
        return [Hit(best[c].chunk, scores[c], best[c].bm25, best[c].dense) for c in ranked]
