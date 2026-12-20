"""Query processing before retrieval: normalisation, metadata-filter extraction, rewriting, multi-query, HyDE.

- **Normalisation**: whitespace/quotes cleanup (always on, cheap).
- **Filter extraction**: turns "buts de Mbappé à l'Euro 2024" into ``{"competition": "Euro 2024"}`` so that only
  matching chunks are searched. Two built-ins: ``rules`` (regex -> field/value table from the config) and ``llm``
  (JSON extraction restricted to declared fields). Domain packages can plug their own: ``"package.module:callable"``
  taking the question and returning ``(question, filters)``.
- **Rewriting**: an LLM turns a conversational / vague question into a self-contained search query.
- **Multi-query**: an LLM writes N paraphrases; every variant is searched and the rankings are fused (RRF).
  Helps when the user's words differ from the corpus' words (the main weakness of lexical retrieval).
- **HyDE** (Hypothetical Document Embeddings): an LLM writes a plausible *answer passage*; its embedding is used
  for the dense search (answers look more like passages than questions do). Never shown to the user and never
  used as evidence: only to find real passages.
"""
from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass, field

_REWRITE = """Rewrite the user question as one short, self-contained search query in the same language.
Keep every name, number, date and identifier. Return only the query."""

_MULTI = """Write {n} different reformulations of the question, in the same language, using synonyms and other
plausible wordings (keep names, numbers and identifiers). Return only JSON: {{"queries": ["...", ...]}}"""

_HYDE = """Write a short factual passage (2-3 sentences) in the same language that would answer the question,
as it could appear in the reference documentation. Invent plausible details if needed: it is only used to search.
Return only the passage."""

_FILTERS = """Extract metadata filters from the question. Allowed fields and their possible values:
{fields}
Return only JSON: {{"filters": {{"field": "value", ...}}}} with only fields that the question explicitly states
(empty object if none). Values must be copied from the allowed values."""


def normalize(question: str) -> str:
    q = question.replace("\u2019", "'").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", q).strip()


def _json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        return json.loads(m.group(0) if m else raw)
    except (json.JSONDecodeError, TypeError):
        return {}


@dataclass
class QueryPlan:
    original: str
    search_query: str
    variants: list[str] = field(default_factory=list)
    hyde_passage: str | None = None
    filters: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"original": self.original, "search_query": self.search_query, "variants": self.variants,
                "hyde_passage": self.hyde_passage, "filters": self.filters, "notes": self.notes}


class RuleFilterExtractor:
    """``rules: [{field: competition, pattern: "euro\\s*2024", value: "Euro 2024"}, ...]`` (case-insensitive).

    The matched text is left in the question (it still helps lexical retrieval).
    """

    def __init__(self, rules: list[dict]):
        self.rules = [(r["field"], re.compile(r["pattern"], re.IGNORECASE), r.get("value")) for r in rules]

    def __call__(self, question: str) -> tuple[str, dict]:
        filters: dict = {}
        for name, pattern, value in self.rules:
            m = pattern.search(question)
            if m and name not in filters:
                filters[name] = value if value is not None else m.group(0)
        return question, filters


class LLMFilterExtractor:
    def __init__(self, llm, fields: dict[str, list]):
        self.llm, self.fields = llm, fields

    def __call__(self, question: str) -> tuple[str, dict]:
        desc = "\n".join(f"- {k}: {', '.join(map(str, v))}" for k, v in self.fields.items())
        raw = self.llm.chat([{"role": "system", "content": _FILTERS.format(fields=desc)},
                             {"role": "user", "content": question}], json_schema={"type": "object"})
        proposed = _json(raw).get("filters", {}) or {}
        # keep only declared fields and allowed values: the LLM must not invent a filter that empties the index
        ok = {}
        for k, v in proposed.items():
            allowed = self.fields.get(k)
            if allowed is not None and any(str(v).lower() == str(a).lower() for a in allowed):
                ok[k] = next(a for a in allowed if str(v).lower() == str(a).lower())
        return question, ok


def load_extractor(spec: str):
    module, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(module), attr)
    return obj() if isinstance(obj, type) else obj


class QueryProcessor:
    """Config (``query:`` section): ``rewrite`` (bool), ``multi_query`` (int, 0 = off), ``hyde`` (bool),
    ``filters`` ({kind: rules|llm|"module:callable", rules: [...], fields: {...}})."""

    def __init__(self, cfg: dict | None = None, llm=None):
        self.cfg = cfg or {}
        self.llm = llm
        fcfg = self.cfg.get("filters") or {}
        kind = fcfg.get("kind")
        if not kind:
            self.extractor = None
        elif kind == "rules":
            self.extractor = RuleFilterExtractor(fcfg.get("rules", []))
        elif kind == "llm":
            self.extractor = LLMFilterExtractor(self._need_llm("filters.kind=llm"), fcfg.get("fields", {}))
        else:
            self.extractor = load_extractor(kind)

    def _need_llm(self, what: str):
        if self.llm is None or not hasattr(self.llm, "chat"):
            raise ValueError(f"query {what} needs a chat LLM: set query.llm (e.g. kind: mistral) or llm.kind")
        return self.llm

    def plan(self, question: str, rewrite: bool | None = None, multi_query: int | None = None,
             hyde: bool | None = None, extract_filters: bool = True) -> QueryPlan:
        q = normalize(question)
        p = QueryPlan(original=question, search_query=q)
        if extract_filters and self.extractor is not None:
            try:
                p.search_query, p.filters = self.extractor(q)
            except Exception as exc:  # noqa: BLE001 — a broken extractor must not break the query
                p.notes.append(f"filter extraction failed: {exc}")
        rewrite = self.cfg.get("rewrite", False) if rewrite is None else rewrite
        multi_query = self.cfg.get("multi_query", 0) if multi_query is None else multi_query
        hyde = self.cfg.get("hyde", False) if hyde is None else hyde
        if rewrite:
            out = normalize(self._need_llm("rewrite").chat([{"role": "system", "content": _REWRITE},
                                                            {"role": "user", "content": p.search_query}]))
            if out:
                p.search_query = out.strip('"')
        if multi_query:
            raw = self._need_llm("multi_query").chat(
                [{"role": "system", "content": _MULTI.format(n=multi_query)},
                 {"role": "user", "content": p.search_query}], json_schema={"type": "object"})
            p.variants = [normalize(v) for v in _json(raw).get("queries", []) if isinstance(v, str) and v.strip()]
            p.variants = p.variants[:multi_query]
        if hyde:
            p.hyde_passage = normalize(self._need_llm("hyde").chat([{"role": "system", "content": _HYDE},
                                                                    {"role": "user", "content": p.search_query}]))
        return p
