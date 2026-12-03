import json

from grounded_rag.bm25 import BM25
from grounded_rag.generator import generate, quote_supported
from grounded_rag.ingest import Chunk, split_markdown
from grounded_rag.retriever import Hit, rrf
from grounded_rag.text import fold, tokenize


def test_fold_and_identifiers():
    assert fold("Sécurité Électrique") == "securite electrique"
    toks = tokenize("Code E-214 dans nav2_params.yaml, coupe-t-il ?")
    assert "e-214" in toks and "214" in toks and "nav2_params.yaml" in toks
    assert "coupe-t-il" not in toks and "coupe" in toks


def test_split_markdown_keeps_heading_path():
    md = "# Manuel\n\n## Batterie\n\nLa batterie fait 48 V.\n\n## Freins\n\nDistance d'arrêt 0,9 m."
    chunks = split_markdown(md, "doc.md")
    assert [c.section for c in chunks] == ["Manuel > Batterie", "Manuel > Freins"]
    assert chunks[0].text.startswith("Manuel > Batterie")


def test_bm25_ranks_exact_identifier_first():
    texts = ["Le code E-214 signale une perte de localisation.", "La batterie se recharge en 45 minutes.",
             "Le code E-205 signale un chemin bloqué."]
    scores = BM25().fit(texts).scores("que veut dire E-214")
    assert scores.argmax() == 0


def test_rrf_rewards_agreement():
    import numpy as np

    fused = rrf([np.array([0, 1, 2]), np.array([1, 0, 2])])
    assert fused[2] < fused[0] == fused[1]


def test_quote_verification():
    passage = "Un appui coupe l'alimentation des moteurs en moins de 50 ms."
    assert quote_supported("coupe l'alimentation des moteurs en moins de 50 ms", passage)
    assert quote_supported("COUPE L'ALIMENTATION DES MOTEURS", passage)  # case-insensitive
    assert not quote_supported("le robot coupe les moteurs en 10 secondes", passage)


class ScriptedLLM:
    """Returns pre-written JSON answers in order, to exercise validation and retry."""

    name = "scripted"

    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), []

    def complete(self, question, passages, feedback=None):
        self.calls.append(feedback)
        return self.outputs.pop(0)


def _hits():
    c = Chunk("id1", "manual.md", "Freins", "Freins\nLa distance d'arrêt à 1,5 m/s doit rester inférieure à 0,9 m.")
    return [Hit(c, 1.0, 1.0, 1.0)]


def _ans(quote, answerable=True, source=1):
    return json.dumps({"answerable": answerable, "answer": "0,9 m", "citations": [{"source": source, "quote": quote}]})


def test_grounded_answer_passes():
    ans = generate("distance d'arrêt ?", _hits(), ScriptedLLM(_ans("doit rester inférieure à 0,9 m")))
    assert ans.status == "grounded" and ans.citations[0].doc == "manual.md"


def test_hallucinated_quote_triggers_retry_then_abstains():
    llm = ScriptedLLM(_ans("la distance d'arrêt est de 2 m"), _ans("valeur inventée de 3 m"))
    ans = generate("distance d'arrêt ?", _hits(), llm)
    assert ans.status == "unverified" and ans.attempts == 2
    assert llm.calls[1] and "could not be verified" in llm.calls[1]  # corrective feedback was sent


def test_retry_can_recover():
    llm = ScriptedLLM(_ans("inventé", source=7), _ans("inférieure à 0,9 m"))
    assert generate("q", _hits(), llm).status == "grounded"


def test_invalid_json_then_refusal():
    llm = ScriptedLLM("not json at all", json.dumps({"answerable": False, "answer": "Pas dans la doc.", "citations": []}))
    ans = generate("prix ?", _hits(), llm)
    assert ans.status == "refused"


def test_no_hits_means_refusal():
    assert generate("q", [], ScriptedLLM()).status == "refused"
