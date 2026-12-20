import json

import pytest
from conftest import FakeChatLLM, FakeEmbedder, FakeReranker, answer_json

from grounded_rag.faithfulness import (
    LexicalChecker,
    LLMChecker,
    make_checker,
    split_claims,
)
from grounded_rag.generator import generate
from grounded_rag.ingest import Chunk
from grounded_rag.pipeline import RAGPipeline, deep_merge, load_config
from grounded_rag.retriever import Hit
from grounded_rag.trace import format_trace

P1 = "Batterie\nLa batterie de 48 V se recharge en 45 minutes sur la station."
P2 = "Freins\nLa distance de freinage est de 0,9 m à pleine vitesse."


def hits():
    return [Hit(Chunk("a", "doc.md", "Batterie", P1), 1, 1, 0), Hit(Chunk("b", "doc.md", "Freins", P2), 0.5, 1, 0)]


def test_lexical_checker_catches_invented_number_and_unrelated_claim():
    chk = LexicalChecker(0.5)
    good, bad_num, off = chk.check(["La batterie se recharge en 45 minutes.", "La batterie se recharge en 30 minutes.",
                                    "Le robot coûte cher et pèse lourd."], [P1, P2])
    assert good.supported and good.passage == 1
    assert not bad_num.supported and "30" in bad_num.reason
    assert not off.supported


def test_split_claims_skips_verified_quotes():
    ans = "La batterie se recharge en 45 minutes sur la station. Elle coûte 900 euros."
    assert split_claims(ans, ["La batterie se recharge en 45 minutes sur la station."]) == ["Elle coûte 900 euros."]
    assert split_claims("Oui.") == ["Oui."]


class Scripted:
    name = "scripted"

    def __init__(self, *outs):
        self.outs, self.feedbacks = list(outs), []

    def complete(self, question, passages, feedback=None):
        self.feedbacks.append(feedback)
        return self.outs.pop(0)


def test_generation_retries_then_abstains_on_unfaithful_claim():
    q = "La batterie se recharge en 45 minutes sur la station."
    bad = answer_json(True, q + " Elle coûte 900 euros.", [(1, q)])
    llm = Scripted(bad, bad)
    ans = generate("Temps de charge ?", hits(), llm, faithfulness=LexicalChecker())
    assert ans.status == "unverified" and ans.attempts == 2
    assert "900" in llm.feedbacks[1] and "not supported" in ans.errors[0]


def test_generation_accepts_faithful_paraphrase_after_retry():
    q = "La batterie de 48 V se recharge en 45 minutes"
    llm = Scripted(answer_json(True, "Recharge en 30 minutes.", [(1, q)]),
                   answer_json(True, "La batterie se recharge en 45 minutes sur la station.", [(1, q)]))
    ans = generate("Temps de charge ?", hits(), llm, faithfulness=make_checker("lexical"))
    assert ans.status == "grounded" and ans.attempts == 2 and ans.claims[0]["supported"]
    assert ans.citations[0].source == 1


def test_llm_judge_and_fallback():
    judge = LLMChecker(FakeChatLLM('{"supported": [true, false]}'))
    a, b = judge.check(["La batterie se recharge en 45 minutes.", "Autre chose."], [P1])
    assert a.supported and not b.supported
    broken = LLMChecker(FakeChatLLM("not json"))
    assert broken.check(["La batterie se recharge en 45 minutes."], [P1])[0].supported  # lexical fallback
    with pytest.raises(ValueError):
        make_checker({"kind": "llm"}, llm=None)
    assert make_checker("off") is None


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "robot.md").write_text("""---
product: AMR-200
year: 2024
---
# Manuel

## Batterie

La batterie lithium de 48 V se recharge en 45 minutes sur la station de charge.

## Freins

La distance de freinage est de 0,9 m à pleine vitesse. """ + " ".join(f"détail{i}" for i in range(200)) + """

## Codes

Le code E-214 signale une perte de localisation.
""", encoding="utf-8")
    (tmp_path / "old.md").write_text("---\nproduct: AMR-100\nyear: 2019\n---\n# Ancien\n\n## Batterie\n\n"
                                     "La batterie de 24 V se recharge en 3 heures.\n", encoding="utf-8")
    return tmp_path


def test_pipeline_defaults_trace_and_filters(corpus):
    rag = RAGPipeline({"corpus": str(corpus), "retrieval": {"mode": "bm25"}})
    ans = rag.ask("Recharge de la batterie ?", trace=True,
                  filters={"product": "AMR-200"})
    assert ans.status == "grounded" and "45 minutes" in ans.answer
    stages = [s["stage"] for s in ans.trace["stages"]]
    assert stages == ["query", "retrieve", "generate"]
    assert ans.trace["stages"][1]["filters"] == {"product": "AMR-200"}
    assert all(h["doc"] == "robot.md" for h in ans.trace["stages"][1]["hits"])
    assert "retrieve" in format_trace(ans.trace)
    old = rag.ask("Recharge de la batterie ?", filters={"year": {"lte": 2020}})
    assert "3 heures" in old.answer


def test_pipeline_parent_child_rerank_and_rule_filters(corpus, monkeypatch):
    import grounded_rag.pipeline as pl

    monkeypatch.setattr(pl, "make_reranker", lambda cfg, llm=None: FakeReranker("E-214") if cfg["kind"] != "none" else None)
    monkeypatch.setattr(pl, "make_embedder", lambda cfg: FakeEmbedder())
    cfg = {"corpus": str(corpus), "chunking": {"strategy": "parent_child", "child_words": 40, "child_overlap": 10},
           "retrieval": {"mode": "hybrid", "top_k": 2}, "rerank": {"kind": "fake", "top_n": 10},
           "query": {"filters": {"kind": "rules", "rules": [{"field": "product", "pattern": r"amr-?100", "value": "AMR-100"}]}}}
    rag = RAGPipeline(cfg)
    assert rag.parents and all("parent_id" in c.meta for c in rag.chunks)
    ans = rag.ask("Que signifie le code E-214 ?", trace=True)
    names = [s["stage"] for s in ans.trace["stages"]]
    assert names == ["query", "retrieve", "rerank", "parents", "generate"]
    assert ans.status == "grounded" and "E-214" in ans.answer
    # rule-based filter extraction
    ans = rag.ask("Recharge de la batterie de l'AMR100 ?", trace=True)
    assert ans.trace["stages"][0]["filters"] == {"product": "AMR-100"}
    assert {h["doc"] for h in ans.trace["stages"][1]["hits"]} == {"old.md"}
    # an auto-extracted filter that matches nothing is dropped instead of returning nothing
    rag.query.extractor = lambda q: (q, {"product": "AMR-999"})
    ans = rag.ask("Que signifie le code E-214 ?", trace=True)
    assert "note" in ans.trace["stages"][1] and ans.status == "grounded"


def test_pipeline_multi_query_and_hyde_with_query_llm(corpus, monkeypatch):
    import grounded_rag.pipeline as pl

    llm = FakeChatLLM('{"queries": ["autonomie accumulateur charge"]}', "La batterie se recharge en 45 minutes.")
    real = pl.make_llm
    monkeypatch.setattr(pl, "make_llm", lambda cfg, idf=None: llm if cfg.get("kind") == "fake" else real(cfg, idf))
    rag = RAGPipeline({"corpus": str(corpus), "query": {"llm": {"kind": "fake"}}})
    ans = rag.ask("Quelle autonomie ?", multi_query=1, trace=True)
    assert ans.trace["stages"][0]["variants"] == ["autonomie accumulateur charge"]
    ans = rag.ask("Quelle autonomie ?", hyde=True, mode="dense", trace=True)
    assert ans.trace["stages"][0]["hyde_passage"].startswith("La batterie")


def test_config_merge_keeps_defaults():
    cfg = deep_merge(load_config(None), {"retrieval": {"mode": "bm25"}, "query": {"rewrite": True}})
    assert cfg["retrieval"]["mode"] == "bm25" and cfg["retrieval"]["fusion"] == "rrf"
    assert cfg["query"]["rewrite"] and cfg["generation"]["faithfulness"]["kind"] == "lexical"
    json.dumps(cfg)
