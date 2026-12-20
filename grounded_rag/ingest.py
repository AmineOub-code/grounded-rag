"""Load Markdown / text / PDF files and cut them into chunks that remember where they come from.

Three chunking strategies (config ``chunking.strategy``):

- ``markdown`` (default): split on headings first (a chunk never mixes two sections), then by size with overlap
  inside long sections. The heading path is prefixed to the chunk text and kept in ``section``.
- ``sliding``: plain fixed-size windows with overlap over the whole document, headings ignored. A baseline for
  unstructured text, and a useful ablation to show what structure-awareness buys.
- ``parent_child``: index small "child" windows (precise matching) but hand the whole "parent" section to the
  generator (enough context to answer). Children carry ``meta["parent_id"]``.

Every chunk keeps its file, section, page and metadata: YAML front matter of the file (``---`` block at the top),
plus ``heading_path`` and ``level``. Metadata can then be used as query-time filters (see ``filters.py``).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Chunk:
    id: str
    doc: str
    section: str
    text: str
    page: int | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def header(self) -> str:
        loc = f"p.{self.page}" if self.page else self.section
        return f"[{self.doc} · {loc}]"


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)

STRATEGIES = ("markdown", "sliding", "parent_child")


def _windows(words: list[str], size: int, overlap: int):
    if len(words) <= size:
        yield words
        return
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        yield words[start : start + size]
        if start + size >= len(words):
            break


def _make_id(doc: str, section: str, i: int) -> str:
    return hashlib.sha1(f"{doc}|{section}|{i}".encode()).hexdigest()[:10]


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Return (metadata, body). Only a YAML block at the very top of the file counts as front matter."""
    m = _FRONT_MATTER.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        return {}, text
    if not isinstance(meta, dict):
        return {}, text
    return meta, text[m.end():]


def _sections(text: str):
    """Yield (heading_path, body) for every non-empty section of a Markdown document."""
    path: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            body = "\n".join(buf).strip()
            if body:
                yield list(path), body
            buf.clear()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    body = "\n".join(buf).strip()
    if body:
        yield list(path), body


def split_markdown(text: str, doc: str, max_words: int = 220, overlap: int = 40,
                   meta: dict | None = None) -> list[Chunk]:
    """Split on headings first (a section never mixes two topics), then by size inside long sections."""
    chunks: list[Chunk] = []
    for path, body in _sections(text):
        section = " > ".join(path) or doc
        words = body.split(" ")
        for i, win in enumerate(_windows(words, max_words, overlap)):
            # Prefix the heading path: it carries vocabulary the body often omits.
            # (id index = len(chunks) + i, kept exactly as in v0.1 so chunk ids stay stable across versions)
            chunks.append(Chunk(_make_id(doc, section, len(chunks) + i), doc, section, f"{section}\n{' '.join(win)}",
                                meta={**(meta or {}), "heading_path": path, "level": len(path)}))
    return chunks


def split_sliding(text: str, doc: str, max_words: int = 220, overlap: int = 40,
                  meta: dict | None = None) -> list[Chunk]:
    """Fixed-size windows over the whole document; structure is ignored (baseline strategy)."""
    words = " ".join(line.strip() for line in text.splitlines() if line.strip()).split(" ")
    out = []
    for i, win in enumerate(_windows(words, max_words, overlap)):
        if any(win):
            out.append(Chunk(_make_id(doc, "window", i), doc, f"{doc} · fenêtre {i + 1}", " ".join(win),
                             meta={**(meta or {}), "heading_path": [], "level": 0, "window": i}))
    return out


def split_parent_child(text: str, doc: str, parent_max_words: int = 400, child_words: int = 80,
                       child_overlap: int = 20, meta: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """Parents = heading-aware sections (``split_markdown``); children = small windows inside each parent.

    Every child text is prefixed with its heading path too, so it stays matchable on section vocabulary.
    """
    parents = split_markdown(text, doc, parent_max_words, overlap=min(child_overlap, parent_max_words // 4), meta=meta)
    children: list[Chunk] = []
    for p in parents:
        _, _, body = p.text.partition("\n")
        for j, win in enumerate(_windows(body.split(" "), child_words, child_overlap)):
            cid = hashlib.sha1(f"{p.id}|child|{j}".encode()).hexdigest()[:10]
            children.append(Chunk(cid, doc, p.section, f"{p.section}\n{' '.join(win)}", p.page,
                                  meta={**p.meta, "parent_id": p.id}))
    return children, parents


def load_pdf(path: Path, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    from pypdf import PdfReader

    chunks: list[Chunk] = []
    for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()
        for i, win in enumerate(_windows(text.split(" "), max_words, overlap)):
            if win:
                chunks.append(Chunk(_make_id(path.name, str(page_no), i), path.name, f"page {page_no}", " ".join(win),
                                    page=page_no, meta={"heading_path": [], "level": 0}))
    return chunks


def build_chunks(folder: str | Path, chunking: dict | None = None) -> tuple[list[Chunk], dict[str, Chunk]]:
    """Chunk every .md / .txt / .pdf file of ``folder`` with the configured strategy.

    Returns ``(chunks_to_index, parents)``; ``parents`` maps parent id -> parent chunk (empty unless the strategy
    is ``parent_child``).
    """
    ch = {"strategy": "markdown", "max_words": 220, "overlap": 40, **(chunking or {})}
    strategy = ch["strategy"]
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy {strategy!r}; choose one of {STRATEGIES}")
    folder = Path(folder)
    chunks: list[Chunk] = []
    parents: dict[str, Chunk] = {}
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix in {".md", ".markdown", ".txt"}:
            meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
            if strategy == "markdown":
                chunks += split_markdown(body, path.name, ch["max_words"], ch["overlap"], meta)
            elif strategy == "sliding":
                chunks += split_sliding(body, path.name, ch["max_words"], ch["overlap"], meta)
            else:
                kids, pars = split_parent_child(body, path.name, ch.get("parent_max_words", 400),
                                                ch.get("child_words", 80), ch.get("child_overlap", 20), meta)
                chunks += kids
                parents.update({p.id: p for p in pars})
        elif suffix == ".pdf":
            chunks += load_pdf(path, ch["max_words"], ch["overlap"])
    if not chunks:
        raise ValueError(f"No .md, .txt or .pdf files found in {folder}")
    return chunks, parents


def load_corpus(folder: str | Path, max_words: int = 220, overlap: int = 40, strategy: str = "markdown",
                **options) -> list[Chunk]:
    """Backward-compatible entry point: the chunks to index (children for ``parent_child``)."""
    return build_chunks(folder, {"strategy": strategy, "max_words": max_words, "overlap": overlap, **options})[0]
