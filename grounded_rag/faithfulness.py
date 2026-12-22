"""Claim-level faithfulness: every sentence of an answer must be supported by the passages it relies on.

Citation checks (``generator.validate``) prove that each *quote* exists. They do not prove that the *answer text*
says nothing more than the quotes: an LLM can cite a true sentence and add an invented number next to it. So the
answer is split into claims (sentences) and each claim is checked against the cited passages (or all retrieved
passages, ``scope: retrieved``).

Checkers (``generation.faithfulness``):
- ``lexical`` (default, deterministic): every number of the claim appears in one passage, that passage covers at
  least ``min_overlap`` of the claim's content words (accent-insensitive, light stemming), and no clause of the claim
  negates the matching clause of the passage or replaces one of its words by an opposite ("red" for "blue").
  This is word overlap plus a short list of contradictions, not language understanding: prefer ``llm`` or ``nli``
  when a wrong answer has consequences.
- ``llm``: a chat model judges each claim (JSON ``{"supported": [true, false, ...]}``); falls back to lexical on error.
- ``nli``: a multilingual NLI cross-encoder (entailment probability >= ``threshold``); lazy, optional download.
- ``off``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .text import fold, sentences, tokenize

# Words that flip a sentence. Compared clause by clause: a "never" elsewhere in the passage proves nothing.
_NEGATION = re.compile(r"\b(?:ne|n'|pas|jamais|sans|aucune?|inutile|interdite?s?|eviter|faux|not|never|no|without|avoid|"
                       r"forbidden|unnecessary|cannot)(?![a-z])|n't\b")
_ONLY = re.compile(r"\bn(?:e |')(?!.*\b(?:pas|jamais)\b).*?\bque\b")  # "ne ... que" means "only"
_OPPOSITES = [[set(side.split()) for side in line.split("|")] for line in (
    "rouge rouges red | bleu bleue bleus blue | vert verte verts green | jaune jaunes yellow | noir noire black",
    "horaire clockwise | antihoraire counterclockwise anticlockwise", "on | off", "gauche left | droite right",
    "maximale maximal maximum | minimale minimal minimum", "superieur superieure above | inferieur inferieure below",
    "augmenter augmente increase | diminuer diminue reduire decrease reduce", "ouvrir ouvert open | fermer ferme close closed",
    "activer active enable enabled | desactiver desactive disable disabled", "avant front | arriere rear")]
_CLAUSE = re.compile(r"(?<!\d)[,.]|[,.](?!\d)|[!?;:|\n]")


def contradiction(claim: str, passage: str, min_overlap: float = 0.5) -> str:
    """Reason why a clause of the claim contradicts the closest clause of the passage ("" if none does)."""
    clauses = [(c, set(tokenize(c))) for c in _CLAUSE.split(passage) if c.strip()]
    for part in _CLAUSE.split(claim):
        toks = set(tokenize(part))
        scores = [len(toks & t) for _, t in clauses]
        if not toks or not scores or max(scores) < min_overlap * len(toks):
            continue  # no comparable clause: word overlap decides
        closest = [fold(c) for (c, _), n in zip(clauses, scores) if n == max(scores)]
        if all(_negated(part) != _negated(c) for c in closest):
            return "negation differs from the passage"
        words = set(re.findall(r"[a-z]+", fold(part)))
        for group in _OPPOSITES:
            said = [side for side in group if side & words]
            for c in closest:
                source = [side for side in group if side & set(re.findall(r"[a-z]+", c))]
                if said and source and not any(side in source for side in said):
                    return f"'{min(said[0] & words)}' contradicts the passage"
    return ""


def _negated(clause: str) -> bool:
    text = fold(clause).replace("’", "'")
    return bool(_NEGATION.search(text)) and not _ONLY.search(text)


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
    A quote under a negation ("Never" + quote) proves nothing: the whole sentence is then kept as a claim.
    """
    text = answer
    quotes = sorted({q.strip() for q in verified_quotes or [] if q.strip()}, key=len, reverse=True)
    for i, q in enumerate(quotes):
        text = text.replace(q, f"\0{i}\0" + (q[-1] if q[-1] in ".!?" else ""))
    claims = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        own = re.sub(r"\0\d+\0[.!?]?", "\n", part)
        if own != part and _negated(own):
            claims.append(re.sub(r"\0(\d+)\0[.!?]?", lambda m: quotes[int(m[1])], part).strip())
        else:
            short = [c.strip() for c in own.split("\n") if len(c.strip()) <= 15 and numbers(c)]  # "Soit 90 euros."
            claims += [c for c in sentences(own) if tokenize(c) or numbers(c)] + short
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
                reason = (f"word overlap {ov:.2f} < {self.min_overlap}" if ov < self.min_overlap
                          else contradiction(c, passages[i - 1], self.min_overlap))
                out.append(ClaimCheck(c, not reason, i, ov, reason))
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
