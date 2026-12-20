"""Evaluation harness: retrieval quality, answer correctness, and the ability to say "I don't know".

Dataset format (JSON lines): {"id", "question", "answerable", "doc", "section", "keywords", "type"}
- A retrieved chunk is relevant if it comes from `doc` and its heading path contains `section`.
- An answer is correct if it is grounded and contains every `keywords` string (accent/case-insensitive).
- For unanswerable questions, the only correct behaviour is to refuse.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .generator import generate
from .text import fold


def load_dataset(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def is_relevant(chunk, item) -> bool:
    """Relevant = right document and right section. Chunks without a heading path (sliding windows, PDF pages)
    cannot be matched on their section label, so for them the section heading must appear in the chunk text."""
    if chunk.doc != item["doc"]:
        return False
    section = fold(item["section"])
    if section in fold(chunk.section):
        return True
    return not chunk.meta.get("heading_path", True) and section in fold(chunk.text)


def first_relevant_rank(hits, item) -> int | None:
    for rank, h in enumerate(hits, start=1):
        if is_relevant(h.chunk, item):
            return rank
    return None


def retrieval_metrics(retriever, dataset: list[dict], k: int = 5) -> dict:
    rows, by_type = [], defaultdict(list)
    for item in (d for d in dataset if d["answerable"]):
        rank = first_relevant_rank(retriever.search(item["question"], k), item)
        rows.append(rank)
        by_type[item["type"]].append(rank)

    def summary(ranks):
        n = len(ranks)
        return {
            "n": n,
            "recall@1": sum(r is not None and r <= 1 for r in ranks) / n,
            "recall@3": sum(r is not None and r <= 3 for r in ranks) / n,
            f"recall@{k}": sum(r is not None for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n,
            # one relevant section per question -> ideal DCG is 1
            f"ndcg@{k}": sum(1 / math.log2(r + 1) for r in ranks if r) / n,
        }

    return {"all": summary(rows), "by_type": {t: summary(r) for t, r in sorted(by_type.items())}}


def answer_metrics(retriever, llm, dataset: list[dict], k: int = 5) -> dict:
    res, latencies, details = defaultdict(int), [], []
    for item in dataset:
        t0 = time.perf_counter()
        ans = generate(item["question"], retriever.search(item["question"], k), llm)
        latencies.append(time.perf_counter() - t0)
        text = fold(ans.answer + " " + " ".join(c.quote for c in ans.citations))
        if item["answerable"]:
            res["answerable"] += 1
            correct = ans.status == "grounded" and all(fold(kw) in text for kw in item["keywords"])
            res["correct"] += correct
            res["wrong_refusal"] += ans.status != "grounded"
            res["grounded_but_wrong"] += ans.status == "grounded" and not correct
        else:
            res["unanswerable"] += 1
            res["correct_refusal"] += ans.status != "grounded"
        details.append({"id": item["id"], "type": item["type"], "status": ans.status, "answer": ans.answer[:160],
                        "citations": [f"{c.doc} > {c.section}" for c in ans.citations]})
    a, u = res["answerable"] or 1, res["unanswerable"] or 1
    return {
        "answer_accuracy": res["correct"] / a,
        "false_refusal_rate": res["wrong_refusal"] / a,
        "grounded_but_wrong_rate": res["grounded_but_wrong"] / a,
        "correct_refusal_rate": res["correct_refusal"] / u,
        "overall_accuracy": (res["correct"] + res["correct_refusal"]) / (a + u),
        "latency_ms_median": 1000 * statistics.median(latencies),
        "details": details,
    }
