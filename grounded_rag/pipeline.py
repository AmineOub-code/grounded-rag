"""End-to-end pipeline: corpus folder -> chunks -> hybrid index -> grounded answer."""
from __future__ import annotations

import time
from pathlib import Path

import yaml

from .embeddings import make_embedder
from .generator import Answer, generate
from .ingest import load_corpus
from .llm import make_llm
from .retriever import HybridRetriever

DEFAULT_CONFIG = {
    "corpus": "data/demo_corpus",
    "chunking": {"max_words": 220, "overlap": 40},
    "retrieval": {"mode": "hybrid", "top_k": 5, "rrf_k": 60},
    "embedder": {"kind": "hashing"},
    "llm": {"kind": "extractive", "min_coverage": 0.5},
}


def load_config(path: str | Path | None) -> dict:
    cfg = {k: (v.copy() if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
    if path and Path(path).exists():
        for k, v in (yaml.safe_load(Path(path).read_text()) or {}).items():
            cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    return cfg


class RAGPipeline:
    def __init__(self, config: dict | None = None):
        self.cfg = config or load_config(None)
        ch = self.cfg["chunking"]
        t0 = time.perf_counter()
        self.chunks = load_corpus(self.cfg["corpus"], ch["max_words"], ch["overlap"])
        r = self.cfg["retrieval"]
        self.retriever = HybridRetriever(self.chunks, make_embedder(self.cfg["embedder"]), r["mode"], r["rrf_k"])
        self.llm = make_llm(self.cfg["llm"], idf=self.retriever.bm25.idf_map())
        self.index_seconds = time.perf_counter() - t0

    def retrieve(self, question: str, k: int | None = None):
        return self.retriever.search(question, k or self.cfg["retrieval"]["top_k"])

    def ask(self, question: str) -> Answer:
        return generate(question, self.retrieve(question), self.llm)
