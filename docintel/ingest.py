"""Page rendering and region cropping (Layer 1, minimal Phase-0 version)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import fitz  # PyMuPDF

PAGE_DPI = 110    # FinDocMRE: accuracy levels off above ~110 DPI for full pages
CROP_DPI = 150    # crops are small, so render them sharper (capped by MAX_SIDE)
CROP_PAD = 6      # points of context around an evidence bbox
MAX_SIDE = 1280   # px; vision tokens grow with pixel count, so cap memory/latency


def _capped_dpi(rect: fitz.Rect, dpi: int) -> int:
    longest_in = max(rect.width, rect.height) / 72.0
    return max(36, min(dpi, int(MAX_SIDE / longest_in)))


@lru_cache(maxsize=8)
def open_doc(path: str) -> fitz.Document:
    return fitz.open(path)


def render_page(pdf: str | Path, page: int, dpi: int = PAGE_DPI) -> bytes:
    """Render a 1-indexed page to PNG bytes."""
    p = open_doc(str(pdf))[page - 1]
    return p.get_pixmap(dpi=_capped_dpi(p.rect, dpi)).tobytes("png")


def render_crop(pdf: str | Path, page: int, bbox: list[float], dpi: int = CROP_DPI,
                pad: float = CROP_PAD) -> bytes:
    """Render a bbox (PDF points, x0,y0,x1,y1) on a 1-indexed page to PNG bytes."""
    doc = open_doc(str(pdf))
    p = doc[page - 1]
    r = fitz.Rect(bbox) + (-pad, -pad, pad, pad)
    r &= p.rect
    return p.get_pixmap(dpi=_capped_dpi(r, dpi), clip=r).tobytes("png")


def page_text(pdf: str | Path, page: int) -> str:
    """Native (exact) text layer of a 1-indexed page, in reading order by block."""
    doc = open_doc(str(pdf))
    blocks = doc[page - 1].get_text("blocks", sort=True)
    return "\n".join(b[4].strip() for b in blocks if b[4].strip())


def region_text(pdf: str | Path, page: int, bbox: list[float], pad: float = CROP_PAD) -> str:
    """Native text inside a bbox (e.g. a vector chart's printed data labels), one span per line
    with its position, so the model can tie labels to bars/legend entries."""
    p = open_doc(str(pdf))[page - 1]
    r = (fitz.Rect(bbox) + (-pad, -pad, pad, pad)) & p.rect
    spans = []
    for b in p.get_text("dict", clip=r)["blocks"]:
        for ln in b.get("lines", []):
            for sp in ln["spans"]:
                t = sp["text"].strip()
                if t and fitz.Rect(sp["bbox"]).intersects(r):
                    x0, y0 = sp["bbox"][0], sp["bbox"][1]
                    spans.append((round(y0), round(x0), t))
    spans.sort()
    return "\n".join(f"(x={x}, y={y}) {t}" for y, x, t in spans)


def save_png(data: bytes, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)

