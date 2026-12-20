"""Text normalisation and tokenisation shared by every lexical component (FR + EN)."""
from __future__ import annotations

import re
import unicodedata

_STOPWORDS_TEXT = """
    a au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me meme mes moi mon ne nos
    notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous c d j l m n s t y
    est sont etre ete fait faut peut doit cette cet celui celle comme plus ou si quel quelle quels quelles quand comment
    the of and to in is are be for on with as by at or an it this that from which what when how does do can should was
    combien comment pourquoi quoi faire veut dire signifie lequel laquelle partir avant apres tout seul
    much many long whose who where why get there
    """
_STOPWORDS = set(_STOPWORDS_TEXT.split())

_WORD = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def fold(text: str) -> str:
    """Lowercase and strip accents: 'Sécurité' -> 'securite'."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def _stem(token: str) -> str:
    # Very light, language-agnostic suffix stripping: enough to match plural/singular forms.
    for suffix in ("ements", "ement", "ations", "ation", "ions", "ies", "es", "s", "x"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str, stem: bool = True) -> list[str]:
    """Tokens used by BM25.

    Identifiers ('E-214', 'AMR-CB-12', 'nav2_params.yaml', 'inflation_radius') are kept whole AND split into parts,
    so both 'E-214' and 'inflation radius' match. Hyphenated words without digits ('coupe-t-il') are only split.
    """
    out: list[str] = []
    for raw in _WORD.findall(fold(text)):
        parts = re.split(r"[._-]", raw)
        if len(parts) > 1 and (any(ch.isdigit() for ch in raw) or "_" in raw or "." in raw):
            out.append(raw)
        out += parts
    tokens = [t for t in out if t and t not in _STOPWORDS and len(t) > 1]
    return [_stem(t) if stem and t.isalpha() else t for t in tokens]


def sentences(text: str) -> list[str]:
    """Split a passage into sentences / table rows / list items."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" -*|\t") for p in parts if len(p.strip(" -*|\t")) > 15]
