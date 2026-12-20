"""Second-stage reranking: score (question, passage) pairs jointly and keep the best top-k of a larger pool.

A bi-encoder (embeddings) or BM25 scores the question and each passage independently, which is fast but coarse.
A cross-encoder reads both together and is much more precise, but costs one model call per pair: so it only
re-orders the top-N candidates (``rerank.top_n``, e.g. 30) of the first stage.

Backends (``rerank.kind``):
- ``none`` (default)
- ``cross-encoder``: sentence-transformers CrossEncoder (default ``BAAI/bge-reranker-v2-m3``, multilingual).
- ``llm``: asks the configured chat LLM to grade each passage 0-3 (slow, no extra model to download).
"""
from __future__ import annotations

import json
import re

from .retriever import Hit


class CrossEncoderReranker:
    def __init__(self, model: str = "BAAI/bge-reranker-v2-m3", device: str | None = None, batch_size: int = 16,
                 max_length: int = 512):
        from sentence_transformers import (
            CrossEncoder,  # optional dependency, lazy import
        )

        self.name = model
        self._model = CrossEncoder(model, device=device, max_length=max_length)
        self.batch_size = batch_size

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._model.predict([(query, p) for p in passages], batch_size=self.batch_size,
                                                      show_progress_bar=False)]


_GRADE_PROMPT = """Grade how well each numbered passage answers the question, from 0 (irrelevant) to 3 (answers it).
Question: {question}

{passages}

Return only JSON: {{"grades": [g1, g2, ...]}} with one integer per passage, in order."""


class LLMReranker:
    """Listwise grading by a chat model (``llm.chat``). Ties keep the first-stage order."""

    def __init__(self, llm):
        self.llm, self.name = llm, f"llm:{getattr(llm, 'name', 'llm')}"

    def score(self, query: str, passages: list[str]) -> list[float]:
        blocks = "\n\n".join(f"[{i}] {p[:800]}" for i, p in enumerate(passages, start=1))
        raw = self.llm.chat([{"role": "user", "content": _GRADE_PROMPT.format(question=query, passages=blocks)}],
                            json_schema={"type": "object", "properties": {"grades": {"type": "array",
                                                                                     "items": {"type": "integer"}}},
                                         "required": ["grades"]})
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        grades = json.loads(m.group(0) if m else raw).get("grades", [])
        grades = [float(g) for g in grades][: len(passages)]
        return grades + [0.0] * (len(passages) - len(grades))


def rerank(reranker, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
    """Re-order ``hits`` by reranker score (stable on ties) and keep ``top_k``. Scores are stored in ``hit.rerank``."""
    if not hits:
        return []
    scores = reranker.score(query, [h.chunk.text for h in hits])
    for h, s in zip(hits, scores):
        h.rerank = float(s)
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    return [hits[i] for i in order[:top_k]]


def make_reranker(cfg: dict | None, llm=None):
    cfg = cfg or {}
    kind = cfg.get("kind", "none")
    if kind in {"none", None, False}:
        return None
    if kind == "cross-encoder":
        return CrossEncoderReranker(cfg.get("model", "BAAI/bge-reranker-v2-m3"), cfg.get("device"),
                                    cfg.get("batch_size", 16), cfg.get("max_length", 512))
    if kind == "llm":
        if llm is None or not hasattr(llm, "chat"):
            raise ValueError("rerank.kind=llm needs a chat-capable llm (kind: openai or mistral)")
        return LLMReranker(llm)
    raise ValueError(f"unknown reranker kind: {kind}")
