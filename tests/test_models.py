"""Real-model tests: need sentence-transformers and access to huggingface.co. Skipped by default (``-m models``)."""
import pytest

pytestmark = pytest.mark.models
st = pytest.importorskip("sentence_transformers")


def test_e5_ranks_paraphrase_and_caches(tmp_path):
    from grounded_rag.embeddings import make_embedder

    emb = make_embedder({"kind": "sentence-transformers", "model": "intfloat/multilingual-e5-small",
                         "cache_dir": str(tmp_path)})
    docs = emb.encode(["La batterie se recharge en 45 minutes.", "Le code E-214 signale une perte de localisation."])
    q = emb.encode(["Combien de temps faut-il pour charger l'accumulateur ?"], is_query=True)
    assert (docs @ q.T).ravel().argmax() == 0
    emb.encode(["La batterie se recharge en 45 minutes."])
    assert emb.hits >= 1


def test_cross_encoder_reranker():
    from grounded_rag.rerank import make_reranker

    rr = make_reranker({"kind": "cross-encoder", "model": "BAAI/bge-reranker-v2-m3"})
    s = rr.score("Que signifie le code E-214 ?", ["La batterie fait 48 V.", "Le code E-214 signale une perte de localisation."])
    assert s[1] > s[0]


def test_nli_faithfulness():
    from grounded_rag.faithfulness import make_checker

    chk = make_checker({"kind": "nli"})
    ok, bad = chk.check(["La batterie se recharge en 45 minutes.", "La batterie se recharge en 3 heures."],
                        ["La batterie lithium de 48 V se recharge en 45 minutes sur la station."])
    assert ok.supported and not bad.supported
