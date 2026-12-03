"""Regression guard on the demo corpus: the offline pipeline must keep its measured quality."""
from pathlib import Path

import pytest

from grounded_rag.evaluation import answer_metrics, load_dataset, retrieval_metrics
from grounded_rag.pipeline import RAGPipeline, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rag():
    cfg = load_config(ROOT / "config.yaml")
    cfg["corpus"] = str(ROOT / cfg["corpus"])
    return RAGPipeline(cfg)


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(ROOT / "data/eval/qa.jsonl")


def test_retrieval_quality(rag, dataset):
    m = retrieval_metrics(rag.retriever, dataset, k=5)["all"]
    assert m["recall@5"] >= 0.95 and m["mrr"] >= 0.85


def test_answers_and_abstention(rag, dataset):
    a = answer_metrics(rag.retriever, rag.llm, dataset, k=5)
    assert a["correct_refusal_rate"] >= 0.9
    assert a["answer_accuracy"] >= 0.6
    assert a["grounded_but_wrong_rate"] <= 0.05


def test_every_returned_citation_is_verbatim(rag, dataset):
    for item in dataset:
        ans = rag.ask(item["question"])
        for c in ans.citations:
            chunk = next(ch for ch in rag.chunks if ch.id == c.chunk_id)
            assert c.quote.split()[0].lower().strip("|") in chunk.text.lower()
