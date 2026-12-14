"""Chart region -> data table, using the cheapest exact method that works (report section 3.2).

    1. vector   : deterministic parse of PDF drawings + text layer (chart_vector). Exact when it applies.
    2. grounded : VLM sees the crop AND the exact text printed inside it, with positions; its job
                  shrinks from reading digits to assigning given numbers to series/categories.
    3. raster   : line charts embedded as images: gridlines, ticks and line pixels are measured
                  (chart_raster); the VLM only reads the printed axis and legend labels.
    4. plain    : VLM on the image only.

The default is vector -> raster -> plain: on the real charts the grounded prompt made the 2B model worse
(the long span list crowds out the image), so "grounded" must be asked for explicitly.
"""
from __future__ import annotations

from pathlib import Path

import fitz

from . import ingest
from .chart_raster import parse_raster_chart
from .chart_vector import extract, parse_vector_chart
from .derender import PROMPT, parse_table

GROUNDED_SUFFIX = (
    "\n\nThe exact text printed inside the chart, taken from the PDF (x,y = position in the image, "
    "0-1000 from the top-left). Use these strings verbatim for numbers, labels and series names; "
    "only estimate from the axis when a value is not printed:\n{spans}"
)
MAX_SPANS = 120


def region_spans_text(page: fitz.Page, clip: fitz.Rect) -> str:
    ex = extract(page, clip)
    rows = []
    for s in sorted(ex["spans"], key=lambda s: (round(s["cy"]), s["cx"]))[:MAX_SPANS]:
        x = round((s["cx"] - clip.x0) / clip.width * 1000)
        y = round((s["cy"] - clip.y0) / clip.height * 1000)
        rows.append(f"({x},{y}) {s['text']}")
    return "\n".join(rows)


def derender(pdf: str | Path, page_no: int, bbox, vlm=None, image: bytes | None = None,
             methods=("vector", "raster", "plain")) -> dict:
    """Return {"table", "method", "raw"}; table is None if every method failed."""
    doc = ingest.open_doc(str(pdf))
    page = doc[page_no - 1]
    clip = fitz.Rect(bbox) & page.rect
    if "vector" in methods:
        t = parse_vector_chart(page, clip)
        if t is not None:
            return {"table": t, "method": "vector", "raw": None}
    if vlm is None:
        return {"table": None, "method": None, "raw": None}
    if "raster" in methods:
        t, raw = parse_raster_chart(page, clip, vlm)
        if t is not None:
            return {"table": t, "method": "raster", "raw": raw}
    img = image or ingest.render_crop(pdf, page_no, list(clip), pad=0)
    spans = region_spans_text(page, clip) if "grounded" in methods else ""
    if spans:
        prompt, method = PROMPT + GROUNDED_SUFFIX.format(spans=spans), "grounded"
    elif "plain" in methods:
        prompt, method = PROMPT, "plain"
    else:
        return {"table": None, "method": None, "raw": None}
    resp = vlm.ask(prompt, images=[img])
    return {"table": parse_table(resp.text), "method": method, "raw": resp.text}
