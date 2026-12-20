import numpy as np

from grounded_rag.embeddings import CachedEmbedder
from grounded_rag.ingest import Chunk
from grounded_rag.retriever import HybridRetriever, minmax, mmr

TEXTS = [
    ("a.md", "Batterie", "Batterie\nLa batterie lithium de 48 V se recharge en 45 minutes.", {"year": 2022}),
    ("a.md", "Batterie", "Batterie\nLa batterie lithium de 48 V se recharge en 45 minutes sur la station.", {"year": 2022}),
    ("b.md", "Freins", "Freins\nLa distance de freinage est de 0,9 m à pleine vitesse.", {"year": 2023}),
    ("c.md", "Codes", "Codes\nLe code E-214 signale une perte de localisation du robot.", {"year": 2023}),
    ("d.md", "Charge", "Charge\nPour charger l'accumulateur, garer le robot sur la station.", {"year": 2024}),
]


def chunks():
    return [Chunk(f"c{i}", d, s, t, meta=m) for i, (d, s, t, m) in enumerate(TEXTS)]


def test_modes_and_bm25_identifier(fake_embedder):
    r = HybridRetriever(chunks(), fake_embedder, "bm25")
    assert r.search("que veut dire E-214", 1)[0].chunk.id == "c3"
    for mode in ("dense", "hybrid"):
        assert r.search("code E-214", 1, mode=mode)[0].chunk.id == "c3"


def test_weighted_fusion_and_alpha(fake_embedder):
    r = HybridRetriever(chunks(), fake_embedder, "hybrid", fusion="weighted", alpha=0.0)
    final, bm, _ = r.fused_scores("freinage distance")
    assert np.allclose(final[bm > 0], minmax(bm)[bm > 0])
    assert r.search("freinage distance", 1)[0].chunk.id == "c2"


def test_filters_restrict_results(fake_embedder):
    r = HybridRetriever(chunks(), fake_embedder, "hybrid")
    hits = r.search("batterie recharge robot station", 5, filters={"year": {"gte": 2023}})
    assert hits and all(h.chunk.meta["year"] >= 2023 for h in hits)
    assert r.search("batterie", 5, filters={"year": 1990}) == []


def test_mmr_removes_near_duplicates(fake_embedder):
    r = HybridRetriever(chunks(), fake_embedder, "bm25")
    plain = [h.chunk.id for h in r.search("batterie recharge station", 2)]
    diverse = [h.chunk.id for h in r.search("batterie recharge station", 2, mmr_lambda=0.3)]
    assert set(plain) == {"c0", "c1"}  # the two near-identical windows
    assert len({"c0", "c1"} & set(diverse)) == 1


def test_mmr_function_order():
    vecs = np.array([[1.0, 0], [0.99, 0.14], [0, 1.0]])
    assert mmr(None, vecs, np.array([1.0, 0.95, 0.5]), 2, lam=0.5) == [0, 2]


def test_multi_query_fusion(fake_embedder):
    r = HybridRetriever(chunks(), fake_embedder, "bm25")
    hits = r.search_many(["accumulateur", "batterie recharge"], 3)
    ids = [h.chunk.id for h in hits]
    assert "c4" in ids and ({"c0", "c1"} & set(ids))


def test_embedding_cache(tmp_path, fake_embedder):
    emb = CachedEmbedder(fake_embedder, tmp_path)
    a = emb.encode(["un texte", "un autre"])
    calls = fake_embedder.calls
    b = emb.encode(["un texte", "un autre"])
    assert fake_embedder.calls == calls and emb.hits == 2 and np.allclose(a, b)
    emb.encode(["un texte"], is_query=True)  # different prefix -> different cache entry
    assert fake_embedder.calls == calls + 1
