"""Vanilla ingestion and retrieval: one chunk per page, ranked with BM25.

Two ingestion modes (everything downstream is the same):
  text      the page's native PDF text, block by block
  markdown  pymupdf4llm: Markdown with tables as pipe tables and headings; pictures and charts
            (vector ones too) are saved as PNGs and linked in place as ![](images/<file>.png)

Page chunks are cached per PDF and mode (keyed by the file's SHA-256) under cache/vanilla/.
Markdown mode also writes the whole document as <stem>-<sha>-markdown/report.md next to its images/.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache" / "vanilla"
INDEX_VERSION = 2   # 2: markdown cache also stores each page's layout boxes

_TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers ('14.52', '58,283' stay whole; '$' and '%' are dropped)."""
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over pre-tokenized documents."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75, tok=None):
        self.k1, self.b = k1, b
        self.tok = tok or tokenize          # how a query is tokenized: the same way as the docs
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg_len = (sum(self.len) / len(docs) if docs else 0.0) or 1.0
        n = len(docs)
        df = Counter(t for tf in self.tf for t in tf)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = set(self.tok(query))
        out = []
        for tf, length in zip(self.tf, self.len):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            out.append(sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm)
                           for t in terms if t in tf))
        return out


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


MODES = ("text", "markdown")
_IMAGE_LINK = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def extract_pages(pdf: Path) -> list[str]:
    """Native text of every page, block by block in reading order (index 0 = page 1)."""
    with fitz.open(pdf) as doc:
        return ["\n".join(b[4].strip() for b in p.get_text("blocks", sort=True) if b[4].strip())
                for p in doc]


def relink_images(md: str, prefix: str = "images") -> str:
    """Point image links at `<prefix>/<file name>` (pymupdf4llm writes the path it was given)."""
    return _IMAGE_LINK.sub(lambda m: f"![{m.group(1)}]({prefix}/{Path(m.group(2)).name})", md)


def extract_pages_markdown(pdf: Path, out_dir: Path, boxes: list | None = None) -> list[str]:
    """Markdown of every page via pymupdf4llm (index 0 = page 1). Images go to out_dir/images/;
    the whole document is also written to out_dir/report.md with a comment marking each page.
    If `boxes` is a list, it is filled with each page's layout boxes ({"class", "bbox"}: text,
    section-header, caption, table, picture, page-header, ...), for regions.py."""
    import pymupdf4llm

    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    chunks = pymupdf4llm.to_markdown(str(pdf), page_chunks=True, write_images=True,
                                     image_path=str(image_dir), use_ocr=False, show_progress=False)
    with fitz.open(pdf) as doc:
        pages = [""] * doc.page_count
    for c in chunks:
        pages[c["metadata"]["page_number"] - 1] = relink_images(c["text"]).strip()
    if boxes is not None:
        boxes[:] = [[] for _ in pages]
        for c in chunks:
            boxes[c["metadata"]["page_number"] - 1] = [
                {"class": b["class"], "bbox": [round(v, 1) for v in b["bbox"]]} for b in c["page_boxes"]]
    (out_dir / "report.md").write_text(
        "\n\n".join(f"<!-- page {i + 1} -->\n\n{t}" for i, t in enumerate(pages)) + "\n",
        encoding="utf-8")
    return pages


class PageIndex:
    def __init__(self, pdf: Path, pages: list[str], mode: str = "text", boxes: list | None = None):
        self.pdf = Path(pdf)
        self.pages = pages
        self.mode = mode
        self.boxes = boxes          # markdown mode: layout boxes per page
        self.bm25 = BM25([tokenize(t) for t in pages])

    @classmethod
    def load(cls, pdf: str | Path, cache_dir: Path | None = CACHE_DIR, mode: str = "text") -> "PageIndex":
        """Load the cached page chunks for this PDF and mode, extracting (and caching) them if needed.
        With cache_dir=None nothing is cached (markdown images then go to a temporary folder)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        pdf = Path(pdf)
        if cache_dir is None:
            if mode == "text":
                return cls(pdf, extract_pages(pdf), mode)
            import tempfile
            boxes: list = []
            with tempfile.TemporaryDirectory() as tmp:
                return cls(pdf, extract_pages_markdown(pdf, Path(tmp), boxes), mode, boxes)
        sha = file_sha(pdf)
        base = f"{pdf.stem}-{sha[:12]}-{mode}"
        path = cache_dir / f"{base}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("version") == INDEX_VERSION and data.get("sha256") == sha:
                return cls(pdf, data["pages"], mode, data.get("boxes"))
        boxes = None if mode == "text" else []
        pages = (extract_pages(pdf) if mode == "text"
                 else extract_pages_markdown(pdf, cache_dir / base, boxes))
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": INDEX_VERSION, "sha256": sha, "pdf": pdf.name, "mode": mode,
                                    "pages": pages, "boxes": boxes}, ensure_ascii=False), encoding="utf-8")
        return cls(pdf, pages, mode, boxes)

    def __len__(self) -> int:
        return len(self.pages)

    def text(self, page: int) -> str:
        """Text of a 1-indexed page."""
        return self.pages[page - 1]

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        """Top-k (1-indexed page, score), best first. Pages that share no word with the query
        are left out."""
        scored = [(i + 1, s) for i, s in enumerate(self.bm25.scores(query)) if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [(p, round(s, 3)) for p, s in scored[:k]]
