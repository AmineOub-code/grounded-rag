"""Grounded answer generation: schema validation, citation verification, claim-level faithfulness, one corrective
retry, then refusal.

The contract: an answer is returned to the user only if (1) every citation's quote is found in the passage it points
to and (2) every sentence of the answer is supported by the cited passages (``faithfulness`` checker). Otherwise the
model gets one chance to fix it; if it still fails, the system abstains.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .faithfulness import split_claims
from .llm import parse_json
from .retriever import Hit
from .text import fold, tokenize


@dataclass
class Citation:
    doc: str
    section: str
    quote: str
    chunk_id: str
    page: int | None = None
    source: int | None = None  # 1-based passage number in the prompt


@dataclass
class Answer:
    question: str
    status: str  # "grounded" | "refused" | "unverified"
    answer: str
    citations: list[Citation] = field(default_factory=list)
    attempts: int = 1
    errors: list[str] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    trace: dict | None = None
    hits: list = field(default_factory=list, repr=False)  # passages given to the LLM (not serialised)

    def to_dict(self) -> dict:
        d = {"question": self.question, "status": self.status, "answer": self.answer, "attempts": self.attempts,
             "citations": [c.__dict__ for c in self.citations], "errors": self.errors}
        if self.claims:
            d["claims"] = self.claims
        if self.usage:
            d["usage"] = self.usage
        if self.trace is not None:
            d["trace"] = self.trace
        return d


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def quote_supported(quote: str, passage: str, min_overlap: float = 0.85) -> bool:
    """True if the quote appears verbatim (accent/case-insensitive), or if >= 85 % of its words are in the passage
    AND every number it contains is in the passage. Numbers are where hallucinations hurt most (0,9 m vs 2 m)."""
    q, p = " ".join(fold(quote).split()), " ".join(fold(passage).split())
    if q and q in p:
        return True
    if any(n not in _NUMBER.findall(p) for n in _NUMBER.findall(q)):
        return False
    qt = tokenize(quote, stem=False)
    return bool(qt) and sum(t in set(tokenize(passage, stem=False)) for t in qt) / len(qt) >= min_overlap


def validate(data: dict, hits: list[Hit]) -> tuple[list[Citation], list[str]]:
    errors: list[str] = []
    for key in ("answerable", "answer", "citations"):
        if key not in data:
            errors.append(f"missing field '{key}'")
    if errors:
        return [], errors
    cites: list[Citation] = []
    for c in data["citations"]:
        src = c.get("source")
        if not isinstance(src, int) or not 1 <= src <= len(hits):
            errors.append(f"citation source {src!r} is not a passage number (1..{len(hits)})")
            continue
        chunk = hits[src - 1].chunk
        if not quote_supported(str(c.get("quote", "")), chunk.text):
            errors.append(f"quote not found in passage [{src}]: {str(c.get('quote'))[:80]!r}")
            continue
        cites.append(Citation(chunk.doc, chunk.section, c["quote"], chunk.id, chunk.page, src))
    if data["answerable"] and not cites:
        errors.append("answerable=true but no verifiable citation")
    return cites, errors


def check_faithfulness(checker, answer: str, cites: list[Citation], hits: list[Hit], scope: str = "cited"):
    """Returns (claim dicts, error strings). ``scope``: 'cited' passages only, or every 'retrieved' passage."""
    if checker is None:
        return [], []
    if scope == "retrieved":
        passages = [h.chunk.text for h in hits]
    else:
        seen = []
        for c in cites:
            if c.source not in seen:
                seen.append(c.source)
        passages = [hits[s - 1].chunk.text for s in seen]
    claims = split_claims(answer, [c.quote for c in cites])
    if not claims:
        return [], []
    checks = checker.check(claims, passages)
    errors = [f"claim not supported ({c.reason}): {c.claim[:100]!r}" for c in checks if not c.supported]
    return [c.to_dict() for c in checks], errors


def _usage(llm) -> dict:
    return dict(getattr(llm, "last_usage", {}) or {})


def generate(question: str, hits: list[Hit], llm, max_retries: int = 1, faithfulness=None,
             faithfulness_scope: str = "cited", on_token=None) -> Answer:
    if not hits:
        return Answer(question, "refused", "No relevant passage found in the documentation.", attempts=0)
    passages = [h.chunk.text for h in hits]
    feedback, all_errors = None, []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def add_usage():
        u = _usage(llm)
        for k in ("prompt_tokens", "completion_tokens"):
            usage[k] += int(u.get(k, 0) or 0)

    for attempt in range(1, max_retries + 2):
        try:
            data = parse_json(llm.complete(question, passages, feedback, on_token=on_token)
                              if on_token else llm.complete(question, passages, feedback))
        except Exception as exc:  # noqa: BLE001 — invalid JSON or transport error
            add_usage()
            all_errors.append(f"attempt {attempt}: {exc}")
            feedback = "Your previous output was not valid JSON for the schema. Return only the JSON object."
            continue
        add_usage()
        if not data.get("answerable", False):
            return Answer(question, "refused", data.get("answer") or "Not in the documentation.", attempts=attempt,
                          errors=all_errors, usage=_nonzero(usage))
        cites, errors = validate(data, hits)
        claims: list[dict] = []
        if not errors:
            claims, errors = check_faithfulness(faithfulness, data["answer"], cites, hits, faithfulness_scope)
        if not errors:
            return Answer(question, "grounded", data["answer"], cites, attempt, all_errors, claims, _nonzero(usage))
        all_errors += [f"attempt {attempt}: {e}" for e in errors]
        feedback = ("Some parts of your answer could not be verified: " + "; ".join(errors) +
                    ". Copy quotes verbatim from the cited passage, remove any statement (and any number) that the "
                    "cited passages do not support, or set answerable=false.")
    return Answer(question, "unverified", "I could not produce an answer whose sources I can verify.",
                  attempts=max_retries + 1, errors=all_errors, usage=_nonzero(usage))


def _nonzero(usage: dict) -> dict:
    return usage if any(usage.values()) else {}
