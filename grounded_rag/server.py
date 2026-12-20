"""HTTP API (optional dependency: pip install "grounded-rag[api]").

- ``GET /health``: index size and components.
- ``POST /ask``: grounded answer; per-request options mirror the CLI (filters, top_k, mode, rewrite, multi_query,
  hyde, mmr_lambda, rerank) and ``trace: true`` returns per-stage timings, retrieved passages and scores.
- ``POST /ask/stream``: same, as server-sent events (``token`` events while the LLM writes, then one ``answer``).
- ``POST /search``: the passages the generator would receive.
"""
from __future__ import annotations

import json
import queue
import threading

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .pipeline import RAGPipeline


class Question(BaseModel):
    question: str
    top_k: int | None = None
    filters: dict | None = None
    mode: str | None = None
    rewrite: bool | None = None
    multi_query: int | None = None
    hyde: bool | None = None
    mmr_lambda: float | None = None
    rerank: bool | None = None
    trace: bool = False

    def options(self) -> dict:
        o = {"top_k": self.top_k, "filters": self.filters, "mode": self.mode, "rewrite": self.rewrite,
             "multi_query": self.multi_query, "hyde": self.hyde, "mmr_lambda": self.mmr_lambda,
             "rerank_on": self.rerank}
        return {k: v for k, v in o.items() if v is not None}


def create_app(cfg: dict | None = None, pipeline: RAGPipeline | None = None) -> FastAPI:
    rag = pipeline or RAGPipeline(cfg)
    app = FastAPI(title="grounded-rag", description="Answers cite their sources, or the system abstains.")

    @app.get("/health")
    def health():
        return {"chunks": len(rag.chunks), "parents": len(rag.parents), "embedder": rag.retriever.embedder.name,
                "llm": rag.llm.name, "reranker": getattr(rag.reranker, "name", None),
                "faithfulness": getattr(rag.checker, "name", None), "mode": rag.retriever.mode}

    @app.post("/ask")
    def ask(q: Question):
        return rag.ask(q.question, trace=q.trace, **q.options()).to_dict()

    @app.post("/ask/stream")
    def ask_stream(q: Question):
        events: queue.Queue = queue.Queue()

        def work():
            try:
                ans = rag.ask(q.question, trace=q.trace, on_token=lambda t: events.put(("token", t)), **q.options())
                events.put(("answer", ans.to_dict()))
            except Exception as exc:  # noqa: BLE001 — surface the error to the client instead of hanging
                events.put(("error", {"error": str(exc)}))
            events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def gen():
            while (item := events.get()) is not None:
                kind, data = item
                yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/search")
    def search(q: Question):
        opts = q.options()
        return [{"doc": h.chunk.doc, "section": h.chunk.section, "score": h.score, "bm25": h.bm25, "dense": h.dense,
                 "rerank": h.rerank, "text": h.chunk.text} for h in rag.search(q.question, **opts)]

    return app
