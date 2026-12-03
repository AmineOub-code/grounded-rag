"""Command line: grounded-rag ask | eval | serve."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluation import answer_metrics, load_dataset, retrieval_metrics
from .llm import make_llm
from .pipeline import RAGPipeline, load_config
from .retriever import HybridRetriever
from .embeddings import make_embedder


def _print_answer(ans) -> None:
    icon = {"grounded": "✔", "refused": "∅", "unverified": "⚠"}[ans.status]
    print(f"\n{icon} [{ans.status}] {ans.answer}\n")
    for i, c in enumerate(ans.citations, 1):
        loc = f"p.{c.page}" if c.page else c.section
        print(f"  [{i}] {c.doc} · {loc}\n      « {c.quote} »")
    print()


def cmd_ask(args, cfg):
    rag = RAGPipeline(cfg)
    questions = [args.question] if args.question else None
    if args.json:
        print(json.dumps(rag.ask(args.question).to_dict(), ensure_ascii=False, indent=2))
        return
    if questions:
        _print_answer(rag.ask(args.question))
        return
    print(f"{len(rag.chunks)} chunks indexed in {rag.index_seconds:.2f}s. Empty line to quit.")
    for line in sys.stdin:
        if not line.strip():
            break
        _print_answer(rag.ask(line.strip()))


def _fmt(x: float) -> str:
    return f"{100 * x:.1f} %"


def cmd_eval(args, cfg):
    ds = load_dataset(args.dataset)
    rag = RAGPipeline(cfg)
    k = cfg["retrieval"]["top_k"]
    lines = [f"# Evaluation report\n",
             f"- Corpus: `{cfg['corpus']}` ({len(rag.chunks)} chunks) · Dataset: `{args.dataset}` "
             f"({sum(d['answerable'] for d in ds)} answerable, {sum(not d['answerable'] for d in ds)} unanswerable)",
             f"- Embedder: `{rag.retriever.embedder.name}` · LLM: `{rag.llm.name}` · top_k = {k}\n",
             "## Retrieval\n", f"| Mode | Recall@1 | Recall@3 | Recall@{k} | MRR | nDCG@{k} |", "|---|---|---|---|---|---|"]
    out = {"retrieval": {}, "answers": {}}
    modes = ["bm25", "dense", "hybrid"] if args.compare else [cfg["retrieval"]["mode"]]
    for mode in modes:
        r = HybridRetriever(rag.chunks, make_embedder(cfg["embedder"]), mode, cfg["retrieval"]["rrf_k"])
        m = retrieval_metrics(r, ds, k)
        out["retrieval"][mode] = m
        a = m["all"]
        lines.append(f"| {mode} | {_fmt(a['recall@1'])} | {_fmt(a['recall@3'])} | {_fmt(a[f'recall@{k}'])} | "
                     f"{a['mrr']:.3f} | {a[f'ndcg@{k}']:.3f} |")
    m = out["retrieval"][cfg["retrieval"]["mode"]] if cfg["retrieval"]["mode"] in out["retrieval"] else None
    if m:
        lines += ["", f"Recall@{k} by question type ({cfg['retrieval']['mode']}):", "",
                  "| Type | n | Recall@1 | Recall@" + str(k) + " |", "|---|---|---|---|"]
        lines += [f"| {t} | {v['n']} | {_fmt(v['recall@1'])} | {_fmt(v[f'recall@{k}'])} |" for t, v in m["by_type"].items()]
    lines += ["", "## Answers\n"]
    thresholds = args.sweep if (args.sweep and cfg["llm"]["kind"] == "extractive") else [None]
    lines += ["| Setting | Answer accuracy | False refusals | Grounded but wrong | Correct refusals | Overall | Median latency |",
              "|---|---|---|---|---|---|---|"]
    idf = rag.retriever.bm25.idf_map()
    for th in thresholds:
        llm_cfg = dict(cfg["llm"], **({"min_coverage": th} if th is not None else {}))
        a = answer_metrics(rag.retriever, make_llm(llm_cfg, idf=idf), ds, k)
        label = f"min_coverage={th}" if th is not None else rag.llm.name
        out["answers"][label] = a
        lines.append(f"| {label} | {_fmt(a['answer_accuracy'])} | {_fmt(a['false_refusal_rate'])} | "
                     f"{_fmt(a['grounded_but_wrong_rate'])} | {_fmt(a['correct_refusal_rate'])} | "
                     f"{_fmt(a['overall_accuracy'])} | {a['latency_ms_median']:.1f} ms |")
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        Path(args.out).with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_serve(args, cfg):
    from .server import create_app
    import uvicorn

    uvicorn.run(create_app(cfg), host=args.host, port=args.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="grounded-rag", description="Local, evaluable RAG that cites its sources or abstains.")
    p.add_argument("-c", "--config", default="config.yaml")
    p.add_argument("--corpus", help="override the corpus folder")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="ask one question (or start an interactive session)")
    a.add_argument("question", nargs="?")
    a.add_argument("--json", action="store_true")
    e = sub.add_parser("eval", help="evaluate retrieval and answers on a JSONL dataset")
    e.add_argument("--dataset", default="data/eval/qa.jsonl")
    e.add_argument("--compare", action="store_true", help="compare bm25 / dense / hybrid retrieval")
    e.add_argument("--sweep", type=float, nargs="*", help="extractive LLM: list of min_coverage values to compare")
    e.add_argument("--out", help="write the Markdown report here (and a .json next to it)")
    s = sub.add_parser("serve", help="start the HTTP API (needs fastapi + uvicorn)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.corpus:
        cfg["corpus"] = args.corpus
    {"ask": cmd_ask, "eval": cmd_eval, "serve": cmd_serve}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
