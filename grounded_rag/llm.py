"""LLM backends. Both return a JSON *string*, so the same validation path is exercised online and offline.

- OpenAICompatibleLLM: any /v1/chat/completions server (vLLM, Ollama, llama.cpp server, OpenAI, Mistral...).
  Uses `response_format: json_schema` so servers with guided decoding (vLLM, Ollama, Mistral) emit valid JSON.
  Also exposes ``chat()`` (used by query rewriting, HyDE, LLM reranking and LLM-as-judge), optional streaming
  (server-sent events) and the token usage of the last call (``last_usage``).
- ``kind: mistral`` is a preset of the same client: https://api.mistral.ai/v1, ``mistral-small-latest``, key read
  from the ``MISTRAL_API_KEY`` environment variable. The key is never logged nor printed.
- ExtractiveLLM: deterministic, offline stand-in. It picks the passage sentences that best cover the question
  and abstains when coverage is too low. No generation, so it can never hallucinate: a useful baseline and the
  engine behind the test-suite and CI.
"""
from __future__ import annotations

import json
import math
import os
import re

from .text import sentences, tokenize

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source": {"type": "integer"}, "quote": {"type": "string"}},
                "required": ["source", "quote"],
            },
        },
    },
    "required": ["answerable", "answer", "citations"],
}

SYSTEM_PROMPT = """You answer questions about technical documentation using ONLY the numbered passages provided.
Rules:
1. If the passages do not contain the answer, return answerable=false, an empty citations list, and say so briefly.
2. Otherwise answer concisely in the language of the question.
3. Support every factual statement with a citation: `source` is the passage number, `quote` is copied VERBATIM
   from that passage (a short span, max ~30 words). Never paraphrase inside `quote`.
4. Never use outside knowledge, even if you are confident.
Return only JSON matching the schema."""


def build_user_prompt(question: str, passages: list[str]) -> str:
    blocks = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return f"Passages:\n{blocks}\n\nQuestion: {question}"


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 characters per token for FR/EN) when the server does not report usage."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


class OpenAICompatibleLLM:
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1", api_key: str = "EMPTY",
                 temperature: float = 0.0, timeout: int = 120, response_format: str = "json_schema",
                 system_prompt: str | None = None, stream: bool = False, max_tokens: int | None = None):
        self.model, self.base_url, self._api_key = model, base_url.rstrip("/"), api_key
        self.temperature, self.timeout = temperature, timeout
        self.response_format, self.system_prompt = response_format, system_prompt or SYSTEM_PROMPT
        self.stream, self.max_tokens = stream, max_tokens
        self.name = model
        self.last_usage: dict = {}

    def __repr__(self) -> str:  # never print the key
        return f"OpenAICompatibleLLM(model={self.model!r}, base_url={self.base_url!r})"

    def _format(self, json_schema: dict | None) -> dict | None:
        if json_schema is None or self.response_format == "none":
            return None
        if self.response_format == "json_object":
            return {"type": "json_object"}
        return {"type": "json_schema", "json_schema": {"name": "grounded_answer", "schema": json_schema}}

    def chat(self, messages: list[dict], json_schema: dict | None = None, stream: bool | None = None,
             on_token=None, temperature: float | None = None) -> str:
        """One chat completion. Returns the message text; ``on_token(str)`` is called per streamed fragment."""
        import requests

        stream = self.stream if stream is None else stream
        stream = stream or on_token is not None
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature if temperature is None else temperature}
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        fmt = self._format(json_schema)
        if fmt:
            body["response_format"] = fmt
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if not stream:
            r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout, headers=headers)
            r.raise_for_status()
            data = r.json()
            self.last_usage = data.get("usage") or {}
            return data["choices"][0]["message"]["content"]
        body["stream"] = True
        parts: list[str] = []
        with requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout, headers=headers,
                           stream=True) as r:
            r.raise_for_status()
            text = consume_sse(r.iter_lines(decode_unicode=True), parts, on_token)
        self.last_usage = text["usage"] or {"prompt_tokens": sum(estimate_tokens(m["content"]) for m in messages),
                                            "completion_tokens": estimate_tokens("".join(parts)), "estimated": True}
        return "".join(parts)

    def complete(self, question: str, passages: list[str], feedback: str | None = None, on_token=None) -> str:
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": build_user_prompt(question, passages)}]
        if feedback:
            messages.append({"role": "user", "content": feedback})
        return self.chat(messages, json_schema=ANSWER_SCHEMA, on_token=on_token)


def consume_sse(lines, parts: list[str], on_token=None) -> dict:
    """Parse an OpenAI-style server-sent-events stream; appends content deltas to ``parts``."""
    usage = None
    for line in lines:
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = (choice.get("delta") or {}).get("content")
            if delta:
                parts.append(delta)
                if on_token:
                    on_token(delta)
    return {"usage": usage}


class ExtractiveLLM:
    name = "extractive-baseline"

    def __init__(self, min_coverage: float = 0.5, max_sentences: int = 2, idf: dict[str, float] | None = None):
        self.min_coverage, self.max_sentences = min_coverage, max_sentences
        # Corpus IDF (from the BM25 index). A question term unknown to the whole corpus gets the maximum
        # weight: if the key word of a question ("price", "stairs") never occurs, the system should abstain.
        self.idf = idf or {}

    def complete(self, question: str, passages: list[str], feedback: str | None = None, on_token=None) -> str:
        q = set(tokenize(question))
        if not q:
            return json.dumps({"answerable": False, "answer": "Empty question.", "citations": []})
        # A sentence is read together with its section heading (first line of the chunk): "Arrêt d'urgence" is
        # context for "Un appui coupe l'alimentation des moteurs en moins de 50 ms".
        cand, context = [], {}
        for i, p in enumerate(passages, start=1):
            head, _, body = p.partition("\n")
            context[i] = set(tokenize(head))
            cand += [(i, s) for s in sentences(body or head)]
        if self.idf:
            top = max(self.idf.values())
            w = {t: self.idf.get(t, top) for t in q}
        else:  # no corpus statistics: weight by IDF over the retrieved sentences
            df = {t: sum(t in set(tokenize(s)) | context[i] for i, s in cand) for t in q}
            w = {t: math.log(1 + (len(cand) + 1) / (df[t] + 0.5)) for t in q}
        total = sum(w.values())
        scored = []
        for i, s in cand:
            toks = set(tokenize(s)) | context[i]
            scored.append((sum(w[t] for t in q & toks) / total, -len(s), i, s))
        scored.sort(reverse=True)
        if not scored or scored[0][0] < self.min_coverage:
            return json.dumps({"answerable": False, "answer": "The documentation provided does not answer this question.",
                               "citations": []})
        best = [x for x in scored[: self.max_sentences] if x[0] >= self.min_coverage]
        return json.dumps({"answerable": True, "answer": " ".join(s for *_, s in best),
                           "citations": [{"source": i, "quote": s} for *_, i, s in best]}, ensure_ascii=False)


PRESETS = {
    # https://docs.mistral.ai : OpenAI-compatible chat completions, JSON schema structured outputs, SSE streaming.
    "mistral": {"base_url": "https://api.mistral.ai/v1", "model": "mistral-small-latest", "api_key_env": "MISTRAL_API_KEY"},
}


def resolve_api_key(cfg: dict) -> str:
    """Key from the env var named by ``api_key_env`` (preferred), else ``api_key``, else "EMPTY" (local servers)."""
    env = cfg.get("api_key_env")
    if env:
        key = os.environ.get(env)
        if not key:
            raise RuntimeError(f"environment variable {env} is not set: export {env}=... (never put keys in YAML)")
        return key
    return cfg.get("api_key", "EMPTY")


def make_llm(cfg: dict, idf: dict[str, float] | None = None):
    kind = cfg.get("kind", "extractive")
    if kind == "extractive":
        return ExtractiveLLM(cfg.get("min_coverage", 0.5), cfg.get("max_sentences", 2), idf=idf)
    if kind in PRESETS:
        cfg = {**PRESETS[kind], **cfg}
        kind = "openai"
    if kind == "openai":
        return OpenAICompatibleLLM(cfg["model"], cfg.get("base_url", "http://localhost:8000/v1"), resolve_api_key(cfg),
                                   cfg.get("temperature", 0.0), cfg.get("timeout", 120),
                                   cfg.get("response_format", "json_schema"), cfg.get("system_prompt"),
                                   cfg.get("stream", False), cfg.get("max_tokens"))
    raise ValueError(f"unknown llm kind: {kind}")


def parse_json(raw: str) -> dict:
    """Accept bare JSON or JSON wrapped in prose / code fences (for servers that ignore response_format)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))
