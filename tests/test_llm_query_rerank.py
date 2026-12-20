import json

import pytest
import requests
from conftest import FakeChatLLM, FakeReranker

from grounded_rag.ingest import Chunk
from grounded_rag.llm import ANSWER_SCHEMA, OpenAICompatibleLLM, consume_sse, make_llm
from grounded_rag.query import QueryProcessor, RuleFilterExtractor, normalize
from grounded_rag.rerank import LLMReranker, make_reranker, rerank
from grounded_rag.retriever import Hit


class _Resp:
    def __init__(self, payload=None, lines=None):
        self.payload, self.lines = payload, lines or []

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload

    def iter_lines(self, decode_unicode=True):
        return iter(self.lines)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_mistral_preset_reads_key_from_env_and_never_shows_it(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        make_llm({"kind": "mistral"})
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-secret-123")
    llm = make_llm({"kind": "mistral"})
    assert llm.base_url == "https://api.mistral.ai/v1" and llm.model == "mistral-small-latest"
    assert "sk-secret" not in repr(llm) and "sk-secret" not in str(vars(llm).get("name"))
    seen = {}

    def fake_post(url, json=None, timeout=None, headers=None, stream=False):
        seen.update(url=url, body=json, headers=headers)
        return _Resp({"choices": [{"message": {"content": '{"answerable": false, "answer": "x", "citations": []}'}}],
                      "usage": {"prompt_tokens": 120, "completion_tokens": 9}})

    monkeypatch.setattr(requests, "post", fake_post)
    out = llm.complete("Q ?", ["passage"])
    assert json.loads(out)["answerable"] is False
    assert seen["url"].endswith("/chat/completions") and seen["headers"]["Authorization"] == "Bearer sk-secret-123"
    assert seen["body"]["response_format"]["json_schema"]["schema"] == ANSWER_SCHEMA
    assert llm.last_usage["prompt_tokens"] == 120


def test_streaming_collects_deltas(monkeypatch):
    lines = ['data: {"choices":[{"delta":{"content":"Bon"}}]}', "",
             'data: {"choices":[{"delta":{"content":"jour"}}],"usage":{"prompt_tokens":3,"completion_tokens":2}}',
             "data: [DONE]"]
    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(lines=lines))
    llm = OpenAICompatibleLLM("m")
    got = []
    assert llm.chat([{"role": "user", "content": "hi"}], on_token=got.append) == "Bonjour"
    assert got == ["Bon", "jour"] and llm.last_usage["completion_tokens"] == 2
    parts = []
    assert consume_sse(["data: {bad json", "data: [DONE]"], parts) == {"usage": None} and parts == []


def test_response_format_variants():
    assert OpenAICompatibleLLM("m", response_format="json_object")._format({"a": 1}) == {"type": "json_object"}
    assert OpenAICompatibleLLM("m", response_format="none")._format({"a": 1}) is None


def test_rerank_reorders_and_truncates():
    hits = [Hit(Chunk(str(i), "d", "s", t), 1.0 / (i + 1), 0, 0) for i, t in enumerate(
        ["rien a voir", "la batterie se recharge", "batterie recharge station 45 minutes"])]
    out = rerank(FakeReranker(), "batterie recharge station", hits, 2)
    assert [h.chunk.id for h in out] == ["2", "1"] and out[0].rerank == 3
    assert rerank(FakeReranker(), "q", [], 3) == [] and make_reranker({"kind": "none"}) is None
    with pytest.raises(ValueError):
        make_reranker({"kind": "llm"}, llm=object())


def test_llm_reranker_parses_grades():
    llm = FakeChatLLM('{"grades": [0, 3]}')
    assert LLMReranker(llm).score("q", ["a", "b", "c"]) == [0.0, 3.0, 0.0]


def test_query_plan_rewrite_multi_hyde_and_rule_filters():
    llm = FakeChatLLM("buts Mbappé Coupe du monde 2022", '{"queries": ["réalisations de Mbappé au Mondial", "Mbappé a marqué combien"]}',
                      "Kylian Mbappé a marqué 8 buts en Coupe du monde 2022.")
    qp = QueryProcessor({"rewrite": True, "multi_query": 2, "hyde": True,
                         "filters": {"kind": "rules", "rules": [{"field": "competition", "pattern": r"mondial|coupe du monde",
                                                                 "value": "Coupe du monde 2022"}]}}, llm)
    p = qp.plan("  et Mbappé,   il en a mis combien au Mondial ?")
    assert p.filters == {"competition": "Coupe du monde 2022"}
    assert p.search_query == "buts Mbappé Coupe du monde 2022"
    assert len(p.variants) == 2 and p.hyde_passage.startswith("Kylian")
    assert normalize("l\u2019Euro  2024 ") == "l'Euro 2024"


def test_query_features_need_a_chat_llm():
    with pytest.raises(ValueError, match="chat LLM"):
        QueryProcessor({"rewrite": True}, llm=None).plan("q")
    assert QueryProcessor({}).plan("q").search_query == "q"


def test_llm_filter_extractor_keeps_only_allowed_values():
    llm = FakeChatLLM('{"filters": {"competition": "euro 2024", "team": "Atlantis"}}')
    qp = QueryProcessor({"filters": {"kind": "llm", "fields": {"competition": ["Euro 2024", "Coupe du monde 2022"],
                                                               "team": ["France"]}}}, llm)
    assert qp.plan("buts à l'euro").filters == {"competition": "Euro 2024"}


def test_custom_extractor_plugin(monkeypatch):
    import sys
    import types

    mod = types.ModuleType("my_extractor")
    mod.extract = lambda q: (q, {"team": "PSG"}) if "PSG" in q else (q, {})
    monkeypatch.setitem(sys.modules, "my_extractor", mod)
    assert QueryProcessor({"filters": {"kind": "my_extractor:extract"}}).plan("score du PSG").filters == {"team": "PSG"}
    assert RuleFilterExtractor([])("x") == ("x", {})
