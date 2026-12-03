"""Minimal HTTP API (optional dependency: pip install "grounded-rag[api]")."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .pipeline import RAGPipeline


class Question(BaseModel):
    question: str
    top_k: int | None = None


def create_app(cfg: dict) -> FastAPI:
    rag = RAGPipeline(cfg)
    app = FastAPI(title="grounded-rag", description="Answers cite their sources, or the system abstains.")

    @app.get("/health")
    def health():
        return {"chunks": len(rag.chunks), "embedder": rag.retriever.embedder.name, "llm": rag.llm.name}

    @app.post("/ask")
    def ask(q: Question):
        return rag.ask(q.question).to_dict()

    @app.post("/search")
    def search(q: Question):
        return [{"doc": h.chunk.doc, "section": h.chunk.section, "score": h.score, "text": h.chunk.text}
                for h in rag.retrieve(q.question, q.top_k)]

    return app
