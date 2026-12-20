from grounded_rag.filters import matches, parse_cli_filters
from grounded_rag.ingest import (
    Chunk,
    build_chunks,
    parse_front_matter,
    split_markdown,
    split_parent_child,
    split_sliding,
)

DOC = """---
team: PSG
season: 2022
tags: [ligue1, psg]
---
# Saison

## Résultats

""" + " ".join(f"mot{i}" for i in range(300)) + """

## Effectif

Le gardien est Donnarumma.
"""


def test_front_matter_is_parsed_and_removed():
    meta, body = parse_front_matter(DOC)
    assert meta == {"team": "PSG", "season": 2022, "tags": ["ligue1", "psg"]}
    assert body.lstrip().startswith("# Saison")
    assert parse_front_matter("# pas de front matter\n---\n")[0] == {}


def test_markdown_chunks_keep_heading_path_and_metadata():
    meta, body = parse_front_matter(DOC)
    chunks = split_markdown(body, "psg.md", max_words=120, overlap=20, meta=meta)
    sections = [c.section for c in chunks]
    assert sections.count("Saison > Résultats") == 3 and sections[-1] == "Saison > Effectif"
    assert chunks[0].meta["heading_path"] == ["Saison", "Résultats"] and chunks[0].meta["level"] == 2
    assert chunks[0].meta["team"] == "PSG"
    assert all(c.text.startswith(c.section + "\n") for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_sliding_windows_ignore_structure_and_overlap():
    chunks = split_sliding(DOC, "psg.md", max_words=100, overlap=25)
    first, second = chunks[0].text.split(" "), chunks[1].text.split(" ")
    assert first[-25:] == second[:25]
    assert all(c.meta["level"] == 0 for c in chunks)


def test_parent_child_links_children_to_parents():
    _, body = parse_front_matter(DOC)
    kids, parents = split_parent_child(body, "psg.md", parent_max_words=400, child_words=50, child_overlap=10)
    ids = {p.id for p in parents}
    assert len(kids) > len(parents) == 2
    assert all(k.meta["parent_id"] in ids for k in kids)
    assert all(len(k.text.split(" ")) <= 50 + len(k.section.split(" ")) for k in kids)


def test_build_chunks_strategies(tmp_path):
    (tmp_path / "a.md").write_text(DOC, encoding="utf-8")
    md, parents = build_chunks(tmp_path, {"strategy": "markdown", "max_words": 120})
    assert not parents and md[0].meta["team"] == "PSG"
    kids, parents = build_chunks(tmp_path, {"strategy": "parent_child", "child_words": 60})
    assert parents and all(k.meta["parent_id"] in parents for k in kids)
    import pytest

    with pytest.raises(ValueError):
        build_chunks(tmp_path, {"strategy": "nope"})


def _chunk(**meta):
    return Chunk("x", "doc.md", "Euro 2024 > Finale", "texte", meta=meta)


def test_filters_equality_in_range_contains():
    c = _chunk(competition="Coupe du Monde 2022", year=2022, teams=["Argentine", "France"])
    assert matches(c, {"competition": "coupe du monde 2022"})  # accent/case-insensitive equality
    assert matches(c, {"year": {"gte": 2021, "lte": 2022}}) and not matches(c, {"year": {"gt": 2022}})
    assert matches(c, {"teams": "france"})  # list field: any element
    assert matches(c, {"teams": {"in": ["Brésil", "Argentine"]}})
    assert matches(c, {"section": {"contains": "finale"}, "doc": "doc.md"})
    assert not matches(c, {"missing": 1}) and not matches(c, {"year": {"ne": 2022}})
    assert matches(c, None) and matches(c, {})


def test_cli_filter_parsing():
    f = parse_cli_filters(["competition=Euro 2024", "year>=2022", "year<=2023", "team~psg", "stage=finale,demi"])
    assert f == {"competition": "Euro 2024", "year": {"gte": 2022, "lte": 2023}, "team": {"contains": "psg"},
                 "stage": {"in": ["finale", "demi"]}}
