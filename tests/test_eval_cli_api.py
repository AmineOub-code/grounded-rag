import json

import pytest
from conftest import FakeChatLLM

from grounded_rag.ablation import (
    NOT_MEASURED_LLM,
    NOT_MEASURED_MODEL,
    ablation_markdown,
    run_ablation,
)
from grounded_rag.cli import main
from grounded_rag.evaluation import load_dataset
from grounded_rag.ingest import Chunk
from grounded_rag.metrics import context_precision, context_recall, rag_eval, token_f1
from grounded_rag.pipeline import RAGPipeline, load_config
from grounded_rag.retriever import Hit

CFG = load_config("config.yaml")
DS = load_dataset("data/eval/qa.jsonl")


def _h(doc, section, text="x"):
    return Hit(Chunk("i", doc, section, text), 1, 1, 1)


def test_context_precision_and_recall_definitions():
    item = {"doc": "a.md", "section": "Batterie", "keywords": ["45 minutes", "48 V"]}
    hits = [_h("b.md", "Autre"), _h("a.md", "Manuel > Batterie", "La batterie de 48 V"), _h("a.md", "Batterie")]
    assert context_precision(hits, item) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert context_recall(hits, item) == 0.5
    assert context_precision([], item) == 0.0 and context_precision(hits, {"section": ""}) is None
    assert token_f1("la batterie se recharge", "batterie recharge vite") == pytest.approx(0.8)


def test_rag_eval_on_demo_set_is_consistent():
    rag = RAGPipeline(CFG)
    m = rag_eval(rag, DS, pricing={"input_per_m": 0.1, "output_per_m": 0.3, "currency": "EUR"})
    assert m["n_answerable"] == 30 and m["n_unanswerable"] == 10
    for key in ("context_precision", "context_recall", "faithfulness", "answer_correctness", "refusal_accuracy"):
        assert 0.0 <= m[key] <= 1.0
    assert m["faithfulness"] == 1.0  # extractive answers are verbatim copies of the passages
    assert m["latency_ms_p95"] >= m["latency_ms_p50"] > 0 and m["tokens_in"] > m["tokens_out"] > 0
    assert m["cost"] > 0 and m["cost_currency"] == "EUR"


def test_rag_eval_with_llm_judge():
    rag = RAGPipeline(CFG)
    judge = FakeChatLLM(*(['{"supported": [true, true, true]}', '{"value": 0.9}'] * 40))
    m = rag_eval(rag, DS[:3], judge=judge)
    assert m["judge"] == "fake-chat" and m["answer_relevancy"] == pytest.approx(0.9)


def test_ablation_marks_unavailable_components_instead_of_inventing(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    variants = {"bm25": {"retrieval": {"mode": "bm25"}},
                "e5": {"embedder": {"kind": "sentence-transformers", "model": "intfloat/multilingual-e5-small"}},
                "mistral": {"llm": {"kind": "mistral"}}}
    import builtins

    real_import = builtins.__import__

    def no_st(name, *a, **k):  # simulate a machine without sentence-transformers
        if name.startswith("sentence_transformers"):
            raise ImportError("No module named 'sentence_transformers'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_st)
    rows = run_ablation(CFG, DS[:8], variants)
    assert rows[0]["measured"] and rows[0]["ret_mrr"] > 0
    assert rows[1] == {"variant": "e5", "measured": False, "reason": NOT_MEASURED_MODEL}
    assert rows[2] == {"variant": "mistral", "measured": False, "reason": NOT_MEASURED_LLM}
    md = ablation_markdown(rows)
    assert "| bm25 |" in md and NOT_MEASURED_MODEL in md


def test_cli_ask_search_eval_ablate(tmp_path, capsys):
    main(["ask", "Que signifie le code E-214 ?", "--trace", "--filter", "doc=05_codes_erreur.md"])
    out = capsys.readouterr().out
    assert "[grounded]" in out and "trace" in out and "02_navigation" not in out.split("trace")[0]
    main(["ask", "Que signifie le code E-214 ?", "--json", "--mode", "bm25", "--top-k", "3"])
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "grounded" and data["trace"]["stages"][1]["mode"] == "bm25"
    assert len(data["trace"]["stages"][1]["hits"]) == 3
    main(["search", "arrêt d'urgence", "--mmr", "0.5", "--top-k", "2"])
    assert capsys.readouterr().out.count("\n[") == 1
    main(["--set", "retrieval.mode=bm25", "eval", "--ragas", "--out", str(tmp_path / "r.md")])
    report = (tmp_path / "r.md").read_text()
    assert "RAGAS-style" in report and "| bm25 |" in report
    v = tmp_path / "v.yaml"
    v.write_text("bm25:\n  retrieval: {mode: bm25}\n")
    main(["ablate", "--variants", str(v), "--out", str(tmp_path / "a.md")])
    assert "| bm25 |" in (tmp_path / "a.md").read_text()


def test_api_ask_trace_search_and_stream():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from grounded_rag.server import create_app

    client = TestClient(create_app(CFG))
    assert client.get("/health").json()["faithfulness"] == "lexical"
    r = client.post("/ask", json={"question": "Que signifie le code E-214 ?", "trace": True, "mode": "bm25",
                                  "filters": {"doc": {"in": ["05_codes_erreur.md"]}}}).json()
    assert r["status"] == "grounded" and r["trace"]["stages"][1]["filters"]
    assert {h["doc"] for h in r["trace"]["stages"][1]["hits"]} == {"05_codes_erreur.md"}
    s = client.post("/search", json={"question": "batterie", "top_k": 2}).json()
    assert len(s) == 2 and "bm25" in s[0]
    with client.stream("POST", "/ask/stream", json={"question": "Que signifie le code E-214 ?"}) as resp:
        body = "".join(resp.iter_text())
    assert "event: answer" in body and '"status": "grounded"' in body
