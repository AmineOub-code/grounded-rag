"""Ablation runner: same corpus, same questions, one component changed at a time -> one Markdown table.

Every row is either *measured* or marked *not measured* with the reason (model not downloadable, missing API key,
server unreachable). Nothing is ever estimated or copied from elsewhere.
"""
from __future__ import annotations

import time

from .evaluation import retrieval_metrics
from .metrics import rag_eval
from .pipeline import RAGPipeline, deep_merge

NOT_MEASURED_MODEL = "non mesuré ici (modèle non téléchargeable dans cet environnement)"
NOT_MEASURED_LLM = "non mesuré ici (clé MISTRAL_API_KEY absente ou API injoignable)"

E5 = {"kind": "sentence-transformers", "model": "intfloat/multilingual-e5-small"}
RERANK = {"kind": "cross-encoder", "model": "BAAI/bge-reranker-v2-m3", "top_n": 30}
MISTRAL = {"kind": "mistral"}

DEFAULT_VARIANTS: dict[str, dict] = {
    "bm25": {"retrieval": {"mode": "bm25"}},
    "dense (n-grammes hachés)": {"retrieval": {"mode": "dense"}, "embedder": {"kind": "hashing"}},
    "hybride RRF (n-grammes)": {"retrieval": {"mode": "hybrid", "fusion": "rrf"}, "embedder": {"kind": "hashing"}},
    "hybride pondéré α=0,5": {"retrieval": {"mode": "hybrid", "fusion": "weighted", "alpha": 0.5},
                              "embedder": {"kind": "hashing"}},
    "hybride + MMR λ=0,7": {"retrieval": {"mode": "hybrid", "mmr_lambda": 0.7}, "embedder": {"kind": "hashing"}},
    "découpage fenêtres glissantes": {"chunking": {"strategy": "sliding"}, "retrieval": {"mode": "hybrid"},
                                      "embedder": {"kind": "hashing"}},
    "parent-enfant": {"chunking": {"strategy": "parent_child"}, "retrieval": {"mode": "hybrid"},
                      "embedder": {"kind": "hashing"}},
    "dense e5-small": {"retrieval": {"mode": "dense"}, "embedder": E5},
    "hybride e5-small": {"retrieval": {"mode": "hybrid"}, "embedder": E5},
    "hybride e5-small + reranker": {"retrieval": {"mode": "hybrid"}, "embedder": E5, "rerank": RERANK},
    "hybride + réécriture (Mistral)": {"retrieval": {"mode": "hybrid"}, "query": {"rewrite": True, "llm": MISTRAL}},
    "hybride + multi-requêtes ×3 (Mistral)": {"retrieval": {"mode": "hybrid"}, "query": {"multi_query": 3, "llm": MISTRAL}},
    "HyDE (Mistral)": {"retrieval": {"mode": "hybrid"}, "query": {"hyde": True, "llm": MISTRAL}},
    "génération Mistral": {"retrieval": {"mode": "hybrid"}, "llm": MISTRAL},
}


class _PipelineSearch:
    """Adapter so ``retrieval_metrics`` sees the full pre-generation pipeline (query processing, rerank, parents)."""

    def __init__(self, pipeline):
        self.p = pipeline

    def search(self, query, k=5):
        return self.p.search(query, top_k=k)


def _reason(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ImportError) or any(s in text for s in ("huggingface", "sentence_transformers", "HF", "OSError",
                                                              "LocalEntryNotFound", "snapshot")):
        return NOT_MEASURED_MODEL
    if any(s in text for s in ("MISTRAL_API_KEY", "mistral", "ConnectionError", "HTTPError", "401", "403")):
        return NOT_MEASURED_LLM
    return f"non mesuré ici ({text[:120]})"


def run_ablation(base_cfg: dict, dataset: list[dict], variants: dict[str, dict] | None = None, k: int | None = None,
                 judge=None, pricing: dict | None = None) -> list[dict]:
    rows = []
    for name, over in (variants or DEFAULT_VARIANTS).items():
        cfg = deep_merge(base_cfg, over)
        kk = k or cfg["retrieval"]["top_k"]
        t0 = time.perf_counter()
        try:
            rag = RAGPipeline(cfg)
            ret = retrieval_metrics(_PipelineSearch(rag), dataset, kk)["all"]
            e2e = rag_eval(rag, dataset, judge=judge, pricing=pricing)
        except Exception as exc:  # noqa: BLE001 — component unavailable here: say so, never invent a number
            rows.append({"variant": name, "measured": False, "reason": _reason(exc)})
            continue
        e2e.pop("rows", None)
        rows.append({"variant": name, "measured": True, "k": kk, "index_s": round(rag.index_seconds, 2),
                     "seconds": round(time.perf_counter() - t0, 1), **{f"ret_{m}": v for m, v in ret.items()}, **e2e})
    return rows


def _pct(x):
    return "–" if x is None else f"{100 * x:.0f} %"


def ablation_markdown(rows: list[dict], title: str = "Ablation") -> str:
    k = next((r["k"] for r in rows if r.get("measured")), 5)
    lines = [f"# {title}\n",
             ("Une ligne = une configuration ; tout le reste est identique. Métriques définies dans "
              "`grounded_rag/metrics.py` (juge déterministe sauf mention).\n"),
             (f"| Configuration | Recall@1 | Recall@{k} | MRR | Context precision | Context recall | Faithfulness | "
              "Answer relevancy | Réponses correctes | Refus corrects | Latence p50 / p95 |"),
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["measured"]:
            lines.append(f"| {r['variant']} | {r['reason']} |  |  |  |  |  |  |  |  |  |")
            continue
        lines.append(
            f"| {r['variant']} | {_pct(r['ret_recall@1'])} | {_pct(r[f'ret_recall@{k}'])} | {r['ret_mrr']:.3f} | "
            f"{_pct(r['context_precision'])} | {_pct(r['context_recall'])} | {_pct(r['faithfulness'])} | "
            f"{_pct(r['answer_relevancy'])} | {_pct(r['answer_correctness'])} | {_pct(r['refusal_accuracy'])} | "
            f"{r['latency_ms_p50']:.1f} / {r['latency_ms_p95']:.1f} ms |")
    return "\n".join(lines) + "\n"
