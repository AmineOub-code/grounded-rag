"""Command line: grounded-rag ask | search | eval | ablate | serve.

Every pipeline option of the YAML config can be overridden per command (flags mirror the config keys).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ablation import ablation_markdown, run_ablation
from .embeddings import make_embedder
from .evaluation import answer_metrics, load_dataset, retrieval_metrics
from .filters import parse_cli_filters
from .llm import make_llm
from .pipeline import RAGPipeline, deep_merge, load_config
from .retriever import HybridRetriever
from .trace import format_trace


def _print_answer(ans) -> None:
    icon = {"grounded": "✔", "refused": "∅", "unverified": "⚠"}[ans.status]
    print(f"\n{icon} [{ans.status}] {ans.answer}\n")
    for i, c in enumerate(ans.citations, 1):
        loc = f"p.{c.page}" if c.page else c.section
        print(f"  [{i}] {c.doc} · {loc}\n      « {c.quote} »")
    if ans.trace:
        print("\n" + format_trace(ans.trace))
    print()


def _ask_options(args) -> dict:
    opts = {"filters": parse_cli_filters(args.filter) or None, "top_k": args.top_k, "mode": args.mode,
            "rewrite": True if args.rewrite else None, "multi_query": args.multi_query,
            "hyde": True if args.hyde else None, "mmr_lambda": args.mmr}
    if args.no_rerank:
        opts["rerank_on"] = False
    return {k: v for k, v in opts.items() if v is not None}


def cmd_ask(args, cfg):
    rag = RAGPipeline(cfg)
    opts = _ask_options(args)
    stream = args.stream and getattr(rag.llm, "chat", None) is not None
    on_token = (lambda t: print(t, end="", flush=True)) if stream else None

    def run(q):
        ans = rag.ask(q, trace=args.trace or args.json, on_token=on_token, **opts)
        if stream:
            print()
        if args.json:
            print(json.dumps(ans.to_dict(), ensure_ascii=False, indent=2))
        else:
            _print_answer(ans)

    if args.question:
        run(args.question)
        return
    print(f"{len(rag.chunks)} chunks indexed in {rag.index_seconds:.2f}s. Empty line to quit.")
    for line in sys.stdin:
        if not line.strip():
            break
        run(line.strip())


def cmd_search(args, cfg):
    rag = RAGPipeline(cfg)
    hits = rag.search(args.question, **{k: v for k, v in _ask_options(args).items()})
    for i, h in enumerate(hits, 1):
        extra = f" rerank={h.rerank:.3f}" if h.rerank is not None else ""
        print(f"[{i}] {h.score:.4f} (bm25={h.bm25:.2f} dense={h.dense:.3f}{extra}) {h.chunk.doc} > {h.chunk.section}")
        print("    " + h.chunk.text.replace("\n", " ")[:200])


def _fmt(x: float) -> str:
    return f"{100 * x:.1f} %"


def cmd_eval(args, cfg):
    ds = load_dataset(args.dataset)
    rag = RAGPipeline(cfg)
    k = cfg["retrieval"]["top_k"]
    lines = ["# Evaluation report\n",
             f"- Corpus: `{cfg['corpus']}` ({len(rag.chunks)} chunks) · Dataset: `{args.dataset}` "
             f"({sum(d['answerable'] for d in ds)} answerable, {sum(not d['answerable'] for d in ds)} unanswerable)",
             f"- Embedder: `{rag.retriever.embedder.name}` · LLM: `{rag.llm.name}` · top_k = {k}\n",
             "## Retrieval\n", f"| Mode | Recall@1 | Recall@3 | Recall@{k} | MRR | nDCG@{k} |", "|---|---|---|---|---|---|"]
    out = {"retrieval": {}, "answers": {}}
    modes = ["bm25", "dense", "hybrid"] if args.compare else [cfg["retrieval"]["mode"]]
    for mode in modes:
        r = HybridRetriever(rag.chunks, make_embedder(cfg["embedder"]), mode, cfg["retrieval"]["rrf_k"],
                            cfg["retrieval"].get("fusion", "rrf"), cfg["retrieval"].get("alpha", 0.5))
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
    if args.ragas:
        from .metrics import rag_eval

        judge = make_llm(cfg["generation"]["judge"]) if args.judge and cfg["generation"].get("judge") else None
        r = rag_eval(rag, ds, judge=judge, pricing=cfg.get("pricing"))
        out["ragas"] = r
        lines += ["", f"## End-to-end (RAGAS-style, judge: {r['judge']})\n",
                  "| Context precision | Context recall | Faithfulness | Answer relevancy | Answer correctness | "
                  "Answer F1 | Refusal accuracy | Latency p50 / p95 | Tokens in / out |",
                  "|---|---|---|---|---|---|---|---|---|",
                  f"| {_fmt(r['context_precision'])} | {_fmt(r['context_recall'])} | {_fmt(r['faithfulness'])} | "
                  f"{_fmt(r['answer_relevancy'])} | {_fmt(r['answer_correctness'])} | {_fmt(r['answer_f1'])} | "
                  f"{_fmt(r['refusal_accuracy'])} | {r['latency_ms_p50']:.1f} / {r['latency_ms_p95']:.1f} ms | "
                  f"{r['tokens_in']} / {r['tokens_out']} |"]
    report = "\n".join(lines) + "\n"
    print(report)
    _write(args.out, report, out)


def _write(path, report, data):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(report, encoding="utf-8")
        Path(path).with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str),
                                                   encoding="utf-8")


def cmd_ablate(args, cfg):
    ds = load_dataset(args.dataset)
    variants = None
    if args.variants:
        variants = json.loads(Path(args.variants).read_text(encoding="utf-8")) if args.variants.endswith(".json") \
            else __import__("yaml").safe_load(Path(args.variants).read_text(encoding="utf-8"))
    rows = run_ablation(cfg, ds, variants, pricing=cfg.get("pricing"))
    report = ablation_markdown(rows, f"Ablation · {Path(cfg['corpus']).name} · {args.dataset}")
    print(report)
    _write(args.out, report, rows)


def cmd_serve(args, cfg):
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(cfg), host=args.host, port=args.port)


def _add_query_flags(p):
    p.add_argument("--filter", action="append", metavar="KEY=VALUE",
                   help="metadata filter, repeatable: key=value, key=a,b (in), key>=x, key<=x, key~text, key!=v")
    p.add_argument("--top-k", type=int)
    p.add_argument("--mode", choices=["bm25", "dense", "hybrid"])
    p.add_argument("--rewrite", action="store_true", help="LLM query rewriting")
    p.add_argument("--multi-query", type=int, metavar="N", help="LLM paraphrases fused with RRF")
    p.add_argument("--hyde", action="store_true", help="hypothetical-answer embedding for the dense side")
    p.add_argument("--mmr", type=float, metavar="LAMBDA", help="MMR diversification (0..1, 1 = off)")
    p.add_argument("--no-rerank", action="store_true", help="skip the configured reranker")


def main(argv=None):
    p = argparse.ArgumentParser(prog="grounded-rag", description="Local, evaluable RAG that cites its sources or abstains.")
    p.add_argument("-c", "--config", default="config.yaml")
    p.add_argument("--corpus", help="override the corpus folder")
    p.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE",
                   help="override any config value, e.g. --set retrieval.mode=bm25 --set llm.kind=mistral")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="ask one question (or start an interactive session)")
    a.add_argument("question", nargs="?")
    a.add_argument("--json", action="store_true")
    a.add_argument("--trace", action="store_true", help="print timings, retrieved passages and scores per stage")
    a.add_argument("--stream", action="store_true", help="stream tokens (OpenAI-compatible / Mistral LLMs)")
    _add_query_flags(a)
    s2 = sub.add_parser("search", help="show the passages the generator would receive")
    s2.add_argument("question")
    _add_query_flags(s2)
    e = sub.add_parser("eval", help="evaluate retrieval and answers on a JSONL dataset")
    e.add_argument("--dataset", default="data/eval/qa.jsonl")
    e.add_argument("--compare", action="store_true", help="compare bm25 / dense / hybrid retrieval")
    e.add_argument("--sweep", type=float, nargs="*", help="extractive LLM: list of min_coverage values to compare")
    e.add_argument("--ragas", action="store_true", help="add end-to-end RAGAS-style metrics")
    e.add_argument("--judge", action="store_true", help="use generation.judge (an LLM) for the RAGAS-style metrics")
    e.add_argument("--out", help="write the Markdown report here (and a .json next to it)")
    ab = sub.add_parser("ablate", help="compare pipeline variants (one component changed at a time)")
    ab.add_argument("--dataset", default="data/eval/qa.jsonl")
    ab.add_argument("--variants", help="YAML/JSON file {name: config overrides} (default: built-in list)")
    ab.add_argument("--out", help="write the Markdown report here (and a .json next to it)")
    s = sub.add_parser("serve", help="start the HTTP API (needs fastapi + uvicorn)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.corpus:
        cfg["corpus"] = args.corpus
    for item in args.set or []:
        cfg = deep_merge(cfg, _dotted(item))
    {"ask": cmd_ask, "search": cmd_search, "eval": cmd_eval, "ablate": cmd_ablate, "serve": cmd_serve}[args.cmd](args, cfg)


def _dotted(item: str) -> dict:
    import yaml

    key, _, raw = item.partition("=")
    value = yaml.safe_load(raw) if raw else None
    out: dict = {}
    cur = out
    parts = key.strip().split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value
    return out


if __name__ == "__main__":
    main()
