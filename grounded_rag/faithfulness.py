"""Claim-level faithfulness: every sentence of an answer must be supported by the passages it relies on.

Citation checks (``generator.validate``) prove that each *quote* exists. They do not prove that the *answer text*
says nothing more than the quotes: an LLM can cite a true sentence and add an invented number next to it. So the
answer is split into claims (sentences) and each claim is checked against the cited passages (or all retrieved
passages, ``scope: retrieved``).

Checkers (``generation.faithfulness``):
- ``lexical`` (default, deterministic): every number of the claim appears in one passage, and that passage covers at
  least ``min_overlap`` of the claim's content words (accent-insensitive, light stemming).
- ``llm``: a chat model judges each claim (JSON ``{"supported": [true, false, ...]}``); falls back to lexical on error.
- ``nli``: a multilingual NLI cross-encoder (entailment probability >= ``threshold``); lazy, optional download.
- ``off``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .text import fold, sentences, tokenize

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,_/-][a-z0-9]+)*")


def numbers(text: str) -> list[str]:
    """Numeric facts of a text: standalone numbers ("12", "0.9", "3-0") and identifiers containing digits ("e-214").

    Matching is on whole tokens, so an invented "12" is not "supported" by the identifier "AMR-CB-12".
    Decimal commas are normalised to points.
    """
    out = []
    for tok in _TOKEN.findall(fold(text)):
        if any(ch.isdigit() for ch in tok):
            out.append(tok.replace(",", "."))
    return out


def split_claims(answer: str, verified_quotes: list[str] | None = None) -> list[str]:
    """Sentences of the answer that still need checking.

    Spans copied verbatim from an already-verified citation quote are removed first (they are proven), so only the
    model's own words are checked; leftovers without any content word or number (connectors) are dropped.
    """
    text = answer
    for q in sorted(verified_quotes or [], key=len, reverse=True):
        q = q.strip()
        if q and q in text:
            text = text.replace(q, "\n")
    claims = [c for c in sentences(text) if tokenize(c) or numbers(c)]
    if not verified_quotes and not claims and answer.strip():
        claims = [answer.strip()]
    return claims


@dataclass
class ClaimCheck:
    claim: str
    supported: bool
    passage: int | None  # 1-based index of the supporting passage
    overlap: float
    reason: str = ""

    def to_dict(self) -> dict:
        return {"claim": self.claim, "supported": self.supported, "passage": self.passage,
                "overlap": round(self.overlap, 3), "reason": self.reason}


class LexicalChecker:
    name = "lexical"

    def __init__(self, min_overlap: float = 0.5):
        self.min_overlap = min_overlap

    def check(self, claims: list[str], passages: list[str]) -> list[ClaimCheck]:
        ptoks = [set(tokenize(p)) for p in passages]
        pnums = [set(numbers(p)) for p in passages]
        out = []
        for c in claims:
            ct, cn = set(tokenize(c)), set(numbers(c))
            scored = [(len(ct & toks) / len(ct) if ct else 1.0, i, cn - nums)
                      for i, (toks, nums) in enumerate(zip(ptoks, pnums), start=1)]
            clean = [s for s in scored if not s[2]]  # passages containing every number of the claim
            if clean:
                ov, i, _ = max(clean, key=lambda s: s[0])
                ok = ov >= self.min_overlap
                out.append(ClaimCheck(c, ok, i, ov, "" if ok else f"word overlap {ov:.2f} < {self.min_overlap}"))
            elif scored:
                ov, i, missing = max(scored, key=lambda s: s[0])
                out.append(ClaimCheck(c, False, i, ov, "number(s) not in any passage: " + ", ".join(sorted(missing))))
            else:
                out.append(ClaimCheck(c, False, None, 0.0, "no passage"))
        return out


_JUDGE = """For each numbered claim, say whether it is fully supported by the passages (no extra facts, numbers must
match). Passages:
{passages}

Claims:
{claims}

Return only JSON: {{"supported": [true/false per claim, in order]}}"""


class LLMChecker:
    name = "llm"

    def __init__(self, llm, fallback: LexicalChecker | None = None):
        self.llm, self.fallback = llm, fallback or LexicalChecker()

    def check(self, claims: list[str], passages: list[str]) -> list[ClaimCheck]:
        lex = self.fallback.check(claims, passages)
        try:
            raw = self.llm.chat([{"role": "user", "content": _JUDGE.format(
                passages="\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1)),
                claims="\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1)))}], json_schema={"type": "object"})
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            verdicts = json.loads(m.group(0) if m else raw)["supported"]
        except Exception as exc:  # noqa: BLE001 — judge unavailable -> deterministic fallback
            for c in lex:
                c.reason = (c.reason + f" (llm judge failed: {exc})").strip()
            return lex
        return [ClaimCheck(c.claim, bool(v), c.passage, c.overlap, "" if v else "judged unsupported by LLM")
                for c, v in zip(lex, list(verdicts) + [False] * (len(lex) - len(verdicts)))]


class NLIChecker:
    name = "nli"

    def __init__(self, model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", threshold: float = 0.5):
        from sentence_transformers import CrossEncoder  # optional, lazy

        self._model, self.threshold = CrossEncoder(model), threshold
        labels = getattr(self._model.model.config, "id2label", {}) or {}
        self.entail = next((i for i, lab in labels.items() if str(lab).lower().startswith("entail")), 0)

    def check(self, claims: list[str], passages: list[str]) -> list[ClaimCheck]:
        import numpy as np

        out = []
        for c in claims:
            logits = np.asarray(self._model.predict([(p, c) for p in passages], apply_softmax=True))
            probs = logits[:, self.entail] if logits.ndim == 2 else logits
            i = int(np.argmax(probs))
            ok = float(probs[i]) >= self.threshold
            out.append(ClaimCheck(c, ok, i + 1, float(probs[i]), "" if ok else "not entailed"))
        return out


def make_checker(cfg: dict | None, llm=None):
    cfg = cfg if isinstance(cfg, dict) else {"kind": cfg or "off"}
    kind = cfg.get("kind", "off")
    if kind in {"off", None, False}:
        return None
    if kind == "lexical":
        return LexicalChecker(cfg.get("min_overlap", 0.5))
    if kind == "llm":
        if llm is None or not hasattr(llm, "chat"):
            raise ValueError("faithfulness kind=llm needs a chat LLM (llm.kind openai/mistral or generation.judge)")
        return LLMChecker(llm, LexicalChecker(cfg.get("min_overlap", 0.5)))
    if kind == "nli":
        return NLIChecker(cfg.get("model", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"),
                          cfg.get("threshold", 0.5))
    raise ValueError(f"unknown faithfulness checker: {kind}")
