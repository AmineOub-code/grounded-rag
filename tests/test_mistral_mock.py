"""End-to-end with the Mistral preset, the HTTP layer mocked (no network, no key needed)."""
import json
import re

import requests

from grounded_rag.pipeline import RAGPipeline, load_config

Q = "Que signifie le code E-214 ?"
QUOTE = "E-214 | perte de localisation | relocaliser le robot (voir Navigation)"


def passage_number(prompt: str, needle: str) -> int:
    """Number of the passage ``[n]`` that contains ``needle`` in the user prompt."""
    pos = prompt.index(needle)
    return int([m.group(1) for m in re.finditer(r"\[(\d+)\] ", prompt) if m.start() < pos][-1])


class _Resp:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}], "usage": {"prompt_tokens": 900, "completion_tokens": 40}}


def test_mistral_config_end_to_end(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    calls = []

    def fake_post(url, json=None, timeout=None, headers=None, stream=False):
        calls.append(json)
        system = json["messages"][0]["content"]
        if "verbatim" in system.lower() or "passages provided" in system:
            return _Resp(_answer(passage_number(json["messages"][1]["content"], "E-214 | perte")))
        return _Resp('{"supported": [true]}')

    def _answer(src):
        return json_dumps({"answerable": True, "answer": "Le code E-214 signale une perte de localisation : "
                           "il faut relocaliser le robot.", "citations": [{"source": src, "quote": QUOTE}]})

    json_dumps = json.dumps
    monkeypatch.setattr(requests, "post", fake_post)
    cfg = load_config("configs/mistral.yaml")
    rag = RAGPipeline(cfg)
    ans = rag.ask(Q, trace=True)
    assert ans.status == "grounded", ans.errors
    assert ans.usage == {"prompt_tokens": 900, "completion_tokens": 40}
    assert ans.claims and all(c["supported"] for c in ans.claims)
    assert calls[0]["model"] == "mistral-small-latest" and calls[0]["response_format"]["type"] == "json_schema"
    gen = ans.trace["stages"][-1]
    assert gen["usage"]["prompt_tokens"] == 900


def test_mistral_hallucinated_number_is_caught_then_abstains(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")

    def fake_post(url, json=None, timeout=None, headers=None, stream=False):
        src = passage_number(json["messages"][1]["content"], "E-214 | perte")
        return _Resp(json_dumps({"answerable": True, "answer": "E-214 : perte de localisation depuis 12 secondes.",
                                 "citations": [{"source": src, "quote": QUOTE}]}))

    json_dumps = json.dumps
    monkeypatch.setattr(requests, "post", fake_post)
    rag = RAGPipeline(load_config("configs/mistral.yaml"))
    ans = rag.ask(Q)
    assert ans.status == "unverified" and ans.attempts == 2
    assert any("12" in e for e in ans.errors)
