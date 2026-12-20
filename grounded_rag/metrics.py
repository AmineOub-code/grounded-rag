"""RAGAS-style end-to-end metrics, implemented in-house (no extra dependency, deterministic by default).

Per question, on the passages actually given to the generator:

- **context_precision**: are the relevant passages ranked first? Mean of precision@i over the ranks i that hold a
  relevant passage (RAGAS definition). Relevance = the dataset label (``doc`` + ``section``); with a judge LLM and no
  label, the judge decides.
- **context_recall**: share of the reference facts (``keywords``, or the content words of ``reference``) present in
  the retrieved passages. Did retrieval bring everything needed?
- **faithfulness**: share of answer claims supported by the retrieved passages (lexical checker, or LLM judge).
- **answer_relevancy**: does the answer address the question? Cosine similarity between question and answer in the
  pipeline's embedding space (deterministic proxy); with a judge, a 0-1 grade from the LLM.
- **answer_correctness**: all reference keywords in the grounded answer (binary), plus token F1 against ``reference``
  (or the keywords) for a graded view.
- **refusal accuracy** on unanswerable questions, **latency** p50/p95 and **tokens** (reported by the server, or
  estimated at ~4 characters/token) with an optional cost estimate from ``pricing`` (EUR or USD per 1M tokens).
"""
from __future__ import annotations

import json
import re
import time

import numpy as np

from .evaluation import is_relevant
from .faithfulness import LexicalChecker, LLMChecker, split_claims
from .llm import estimate_tokens
from .text import fold, tokenize


def _relevant(hit, item) -> bool:
    return is_relevant(hit.chunk, {"doc": item.get("doc"), "section": item.get("section", "")})


def context_precision(hits, item, judge=None, question: str = "") -> float | None:
    if not hits:
        return 0.0
    if item.get("doc"):
        rel = [_relevant(h, item) for h in hits]
    elif judge is not None:
        rel = [_judge_bool(judge, f"Is this passage useful to answer the question?\nQuestion: {question}\nPassage: "
                                  f"{h.chunk.text[:1200]}") for h in hits]
    else:
        return None
    if not any(rel):
        return 0.0
    precs = [sum(rel[: i + 1]) / (i + 1) for i, r in enumerate(rel) if r]
    return float(np.mean(precs))


def reference_facts(item) -> list[str]:
    if item.get("keywords"):
        return list(item["keywords"])
    return sorted(set(tokenize(item.get("reference", ""))))


def context_recall(hits, item) -> float | None:
    facts = reference_facts(item)
    if not facts:
        return None
    ctx = fold(" ".join(h.chunk.text for h in hits))
    ctx_toks = set(tokenize(ctx))
    found = [(fold(f) in ctx) if item.get("keywords") else (f in ctx_toks) for f in facts]
    return sum(found) / len(found)


def faithfulness_score(answer, hits, checker) -> float | None:
    """Supported claims / all claims. Spans copied from a verified citation quote count as supported claims."""
    if answer.status != "grounded":
        return None
    quotes = [c.quote for c in answer.citations if c.quote.strip() and c.quote.strip() in answer.answer]
    others = split_claims(answer.answer, quotes)
    if not quotes and not others:
        return None
    checks = checker.check(others, [h.chunk.text for h in hits]) if others else []
    return (len(set(quotes)) + sum(c.supported for c in checks)) / (len(set(quotes)) + len(checks))


def answer_relevancy(question: str, answer, embedder=None, judge=None) -> float | None:
    if answer.status != "grounded":
        return None
    if judge is not None:
        return _judge_grade(judge, f"Rate from 0 to 1 how directly this answer addresses the question.\n"
                                   f"Question: {question}\nAnswer: {answer.answer}")
    if embedder is None:
        q, a = set(tokenize(question)), set(tokenize(answer.answer))
        return len(q & a) / len(q) if q else None
    m = embedder.encode([question, answer.answer])
    m = m.toarray() if hasattr(m, "toarray") else np.asarray(m)
    return float(np.clip(m[0] @ m[1], 0.0, 1.0))


def token_f1(pred: str, ref: str) -> float:
    p, r = tokenize(pred), tokenize(ref)
    if not p or not r:
        return 0.0
    common = sum(min(p.count(t), r.count(t)) for t in set(p) & set(r))
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def _judge_raw(judge, prompt: str) -> dict:
    raw = judge.chat([{"role": "user", "content": prompt + '\nReturn only JSON: {"value": ...}'}],
                     json_schema={"type": "object"})
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    return json.loads(m.group(0) if m else raw)


def _judge_bool(judge, prompt: str) -> bool:
    try:
        return bool(_judge_raw(judge, prompt + " Answer true or false.")["value"])
    except Exception:  # noqa: BLE001
        return False


def _judge_grade(judge, prompt: str) -> float | None:
    try:
        return float(np.clip(float(_judge_raw(judge, prompt)["value"]), 0, 1))
    except Exception:  # noqa: BLE001
        return None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def rag_eval(pipeline, dataset: list[dict], judge=None, pricing: dict | None = None, **options) -> dict:
    """Run ``pipeline.ask`` on every question and compute the metrics above. ``options`` go to ``ask``."""
    checker = LLMChecker(judge) if judge is not None else LexicalChecker(0.5)
    embedder = getattr(pipeline.retriever, "embedder", None)
    rows, lat = [], []
    tok_in = tok_out = 0
    for item in dataset:
        t0 = time.perf_counter()
        ans = pipeline.ask(item["question"], trace=True, **options)
        lat.append(1000 * (time.perf_counter() - t0))
        hits = ans.hits
        gen = next((s for s in ans.trace["stages"] if s["stage"] == "generate"), {})
        tok_in += (ans.usage or {}).get("prompt_tokens") or gen.get("prompt_tokens_est", 0)
        tok_out += (ans.usage or {}).get("completion_tokens") or estimate_tokens(ans.answer)
        row = {"id": item.get("id"), "type": item.get("type"), "status": ans.status, "answerable": item["answerable"]}
        if item["answerable"]:
            text = fold(ans.answer + " " + " ".join(c.quote for c in ans.citations))
            ref = item.get("reference") or " ".join(item.get("keywords", []))
            row.update({
                "context_precision": context_precision(hits, item, judge, item["question"]),
                "context_recall": context_recall(hits, item),
                "faithfulness": faithfulness_score(ans, hits, checker),
                "answer_relevancy": answer_relevancy(item["question"], ans, embedder, judge),
                "correct": ans.status == "grounded" and all(fold(k) in text for k in item.get("keywords", [])),
                "answer_f1": token_f1(ans.answer, ref) if ans.status == "grounded" else 0.0,
                "refused": ans.status != "grounded",
            })
        else:
            row["correct_refusal"] = ans.status != "grounded"
        rows.append(row)
    ans_rows = [r for r in rows if r["answerable"]]
    un_rows = [r for r in rows if not r["answerable"]]
    out = {
        "n_answerable": len(ans_rows), "n_unanswerable": len(un_rows),
        "context_precision": _mean(r["context_precision"] for r in ans_rows),
        "context_recall": _mean(r["context_recall"] for r in ans_rows),
        "faithfulness": _mean(r["faithfulness"] for r in ans_rows),
        "answer_relevancy": _mean(r["answer_relevancy"] for r in ans_rows),
        "answer_correctness": _mean(float(r["correct"]) for r in ans_rows),
        "answer_f1": _mean(r["answer_f1"] for r in ans_rows),
        "false_refusal_rate": _mean(float(r["refused"]) for r in ans_rows),
        "refusal_accuracy": _mean(float(r["correct_refusal"]) for r in un_rows),
        "latency_ms_p50": float(np.percentile(lat, 50)) if lat else None,
        "latency_ms_p95": float(np.percentile(lat, 95)) if lat else None,
        "tokens_in": int(tok_in), "tokens_out": int(tok_out),
        "judge": getattr(judge, "name", None) or "deterministic",
        "rows": rows,
    }
    if pricing:
        out["cost"] = round(tok_in / 1e6 * pricing.get("input_per_m", 0) + tok_out / 1e6 * pricing.get("output_per_m", 0), 6)
        out["cost_currency"] = pricing.get("currency", "")
    return out
