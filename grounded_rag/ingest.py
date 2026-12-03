"""Load Markdown / text / PDF files and cut them into structure-aware chunks.

Every chunk keeps where it came from (file, page, heading path) so that answers can cite it precisely.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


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


def split_markdown(text: str, doc: str, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    """Split on headings first (a section never mixes two topics), then by size inside long sections."""
    chunks: list[Chunk] = []
    path: list[str] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        section = " > ".join(path) or doc
        words = body.split(" ")
        for i, win in enumerate(_windows(words, max_words, overlap)):
            # Prefix the heading path: it carries vocabulary the body often omits.
            chunks.append(Chunk(_make_id(doc, section, len(chunks) + i), doc, section, f"{section}\n{' '.join(win)}"))

    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return chunks


def load_pdf(path: Path, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    from pypdf import PdfReader

    chunks: list[Chunk] = []
    for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()
        for i, win in enumerate(_windows(text.split(" "), max_words, overlap)):
            if win:
                chunks.append(Chunk(_make_id(path.name, str(page_no), i), path.name, f"page {page_no}", " ".join(win), page=page_no))
    return chunks


def load_corpus(folder: str | Path, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    folder = Path(folder)
    chunks: list[Chunk] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in {".md", ".markdown", ".txt"}:
            chunks += split_markdown(path.read_text(encoding="utf-8"), path.name, max_words, overlap)
        elif path.suffix.lower() == ".pdf":
            chunks += load_pdf(path, max_words, overlap)
    if not chunks:
        raise ValueError(f"No .md, .txt or .pdf files found in {folder}")
    return chunks
