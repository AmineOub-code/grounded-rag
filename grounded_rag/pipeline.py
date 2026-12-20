"""End-to-end pipeline: corpus folder -> chunks -> index -> query processing -> retrieval -> reranking ->
(parent expansion) -> grounded generation -> verification. Every stage is optional and set in the YAML config."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import yaml

from .embeddings import make_embedder
from .faithfulness import make_checker
from .generator import Answer, generate
from .ingest import build_chunks
from .llm import build_user_prompt, estimate_tokens, make_llm
from .query import QueryProcessor
from .rerank import make_reranker, rerank
from .retriever import Hit, HybridRetriever
from .trace import Trace

DEFAULT_CONFIG = {
    "corpus": "data/demo_corpus",
    "chunking": {"strategy": "markdown", "max_words": 220, "overlap": 40,
                 "parent_max_words": 400, "child_words": 80, "child_overlap": 20},
    "retrieval": {"mode": "hybrid", "top_k": 5, "rrf_k": 60, "fusion": "rrf", "alpha": 0.5, "mmr_lambda": None,
                  "candidates": 50},
    "embedder": {"kind": "hashing"},
    "rerank": {"kind": "none", "top_n": 30},
    "query": {"rewrite": False, "multi_query": 0, "hyde": False, "filters": {}, "llm": None},
    "llm": {"kind": "extractive", "min_coverage": 0.5},
    "generation": {"max_retries": 1, "faithfulness": {"kind": "lexical", "min_overlap": 0.5}, "scope": "cited",
                   "judge": None},
}


def deep_merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path: str | Path | None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path and Path(path).exists():
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return cfg


def _hit_dict(h: Hit) -> dict:
    return {"id": h.chunk.id, "doc": h.chunk.doc, "section": h.chunk.section, "score": h.score, "bm25": h.bm25,
            "dense": h.dense, "rerank": h.rerank}


class RAGPipeline:
    def __init__(self, config: dict | None = None):
        self.cfg = deep_merge(DEFAULT_CONFIG, config) if config else load_config(None)
        t0 = time.perf_counter()
        self.chunks, self.parents = build_chunks(self.cfg["corpus"], self.cfg["chunking"])
        r = self.cfg["retrieval"]
        self.retriever = HybridRetriever(self.chunks, make_embedder(self.cfg["embedder"]), r["mode"], r["rrf_k"],
                                         r.get("fusion", "rrf"), r.get("alpha", 0.5), r.get("mmr_lambda"),
                                         r.get("candidates", 50))
        self.llm = make_llm(self.cfg["llm"], idf=self.retriever.bm25.idf_map())
        chat = self.llm if hasattr(self.llm, "chat") else None
        q = self.cfg["query"]
        self.query_llm = make_llm(q["llm"]) if q.get("llm") else chat
        self.query = QueryProcessor(q, self.query_llm)
        self.reranker = make_reranker(self.cfg["rerank"], self.query_llm)
        g = self.cfg["generation"]
        self.judge_llm = make_llm(g["judge"]) if g.get("judge") else chat
        self.checker = make_checker(g.get("faithfulness"), self.judge_llm)
        self.index_seconds = time.perf_counter() - t0

    # -- v0.1 API ---------------------------------------------------------------------------------------------
    def retrieve(self, question: str, k: int | None = None, filters: dict | None = None):
        return self.retriever.search(question, k or self.cfg["retrieval"]["top_k"], filters)

    # -- full pipeline ----------------------------------------------------------------------------------------
    def search(self, question: str, *, top_k: int | None = None, filters: dict | None = None, mode: str | None = None,
               rerank_on: bool | None = None, rewrite: bool | None = None, multi_query: int | None = None,
               hyde: bool | None = None, mmr_lambda: float | None = None, trace: Trace | None = None) -> list[Hit]:
        """Query processing + retrieval + reranking + parent expansion. Returns the passages given to the LLM."""
        tr = trace or Trace(enabled=False)
        k = top_k or self.cfg["retrieval"]["top_k"]
        with tr.stage("query") as st:
            plan = self.query.plan(question, rewrite, multi_query, hyde)
            st.update({k2: v for k2, v in plan.to_dict().items() if v and k2 != "original"})
        auto_filters = plan.filters
        active = {**auto_filters, **(filters or {})}
        use_rerank = self.reranker is not None if rerank_on is None else (rerank_on and self.reranker is not None)
        pool = max(k, self.cfg["rerank"].get("top_n", 30)) if use_rerank else k
        with tr.stage("retrieve", mode=mode or self.retriever.mode, filters=active or None) as st:
            hits = self._retrieve(plan, pool, active, mode, mmr_lambda)
            if not hits and auto_filters and not filters:
                st["note"] = "auto filters matched nothing: retried without them"
                hits = self._retrieve(plan, pool, None, mode, mmr_lambda)
            st["hits"] = [_hit_dict(h) for h in hits]
        if use_rerank:
            with tr.stage("rerank", model=self.reranker.name, pool=len(hits)) as st:
                hits = rerank(self.reranker, plan.search_query, hits, k)
                st["hits"] = [_hit_dict(h) for h in hits]
        else:
            hits = hits[:k]
        if self.parents:
            with tr.stage("parents") as st:
                hits = self._expand_parents(hits)
                st["passages"] = len(hits)
        return hits

    def _retrieve(self, plan, k, filters, mode, mmr_lambda):
        if plan.variants:
            return self.retriever.search_many([plan.search_query, *plan.variants], k, filters, mode)
        return self.retriever.search(plan.search_query, k, filters, mode, mmr_lambda, dense_query=plan.hyde_passage)

    def _expand_parents(self, hits: list[Hit]) -> list[Hit]:
        out, seen = [], set()
        for h in hits:
            pid = h.chunk.meta.get("parent_id")
            parent = self.parents.get(pid) if pid else None
            key = pid or h.chunk.id
            if key in seen:
                continue
            seen.add(key)
            out.append(Hit(parent or h.chunk, h.score, h.bm25, h.dense, h.rerank))
        return out

    def ask(self, question: str, *, trace: bool = False, on_token=None, **options) -> Answer:
        tr = Trace(enabled=True)
        hits = self.search(question, trace=tr, **options)
        g = self.cfg["generation"]
        with tr.stage("generate", llm=self.llm.name) as st:
            prompt_tokens = estimate_tokens(build_user_prompt(question, [h.chunk.text for h in hits])) if hits else 0
            ans = generate(question, hits, self.llm, g.get("max_retries", 1), self.checker, g.get("scope", "cited"),
                           on_token)
            st.update({"status": ans.status, "attempts": ans.attempts, "prompt_tokens_est": prompt_tokens,
                       "usage": ans.usage or None})
        ans.hits = hits
        if trace:
            ans.trace = tr.to_dict()
        return ans
