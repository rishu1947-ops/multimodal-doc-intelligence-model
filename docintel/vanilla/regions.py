"""Region-level retrieval: the layout boxes pymupdf4llm finds become search units.

Each region has a page, a bbox (PDF points), a kind and its text, in the same shape as a golden
evidence entry ({"page", "bbox", "kind"}), so the tools path (qa_tools.build_context, decompose)
runs on retrieved evidence exactly as it ran on hand-drawn evidence:

  table   a `table` box
  chart   a `picture` box merged with the heading (or one short line of text) just above it, the
          chart title, and the captions or short lines just below it, the legend; the chart
          parsers need both. A picture counts as a chart if at least MIN_CHART_NUMBERS numbers are
          printed in that region (vector charts), or if it looks like a chart image: mostly white
          with few flat colours (raster charts have no text layer). Photos and logos are skipped.
  text    a `text` or `list-item` box (about one paragraph)

Search units. Paragraphs and charts are searched as one unit: page header + nearest heading + the
region's own text (the page header often carries the statement's name, "Consolidated Statements of
Earnings"). Tables are searched row by row: each row with numbers is a unit of page header + table
heading + section label + row label + column header, and a table scores as its best row. Searched
whole, a 40-row table is one long bag of words: it loses to short paragraphs that repeat the same
phrases, and to short tables that share a few row labels. Row units are short like paragraphs, so
the usual BM25 b = 0.75 fits them (problems log 3.10).

When a question names no kind of source, the best table gets one of the k places (`table_slot`):
numbers in a financial report are mostly in tables, and prose questions otherwise match the MD&A
paragraphs that talk about the same line items. The table must rank in the top TABLE_SLOT_WINDOW,
and it replaces the lowest-ranked paragraph, never a chart.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz

from ..qa_tools import merge_headers, page_rows
from .index import BM25, PageIndex, tokenize

HEADINGS = {"section-header", "caption", "title"}
TEXT = {"text", "list-item"}
TITLE_GAP = 45.0         # pt: a heading this far above a picture is its title
LEGEND_GAP = 25.0        # pt: a caption/text this far below a picture is its legend or note
SHORT_LINE = 25.0        # pt: text boxes taller than this are paragraphs, not titles or legends
MIN_CHART_NUMBERS = 3
# BM25 length normalisation when tables are searched whole (units="regions"). Long tables are long
# because they have many rows, not because they ramble, and at the usual 0.75 short tables that merely
# share the row labels outrank them. Measured on the golden questions (problems log 3.9): b = 0.75 /
# 0.5 / 0.3 / 0 gives the gold region in the top 3 for 55 / 58 / 59 / 55 of 65.
BM25_B = 0.3
BM25_B_ROWS = 0.75      # units="rows": units are short; see the module docstring
UNITS = ("rows", "regions")
TABLE_SLOT_WINDOW = 10  # the table that takes the slot must rank in the top 10: a weak match isn't worth a place
CHART_MIN_WHITE = 0.5    # raster charts: share of near-white pixels ...
CHART_MAX_COLOURS = 64   # ... and distinct colours (RGB quantised to 8 levels per channel)
CHART_MIN_SIZE = (120.0, 80.0)   # pt; smaller pictures are logos and signatures
_NUMBER = re.compile(r"\d[\d,.]*")


@dataclass
class Region:
    page: int
    bbox: list[float]
    kind: str                       # table | chart | text
    title: str = ""
    text: str = ""
    header: str = ""                # the page header
    rows: list[str] = field(default_factory=list, repr=False)   # tables: label text of each row
    intro: str = ""                 # tables: the sentence introducing it ('The table below presents ...')
    search: list[str] = field(default_factory=list, repr=False)

    def evidence(self) -> dict:
        return {"page": self.page, "bbox": [round(v, 1) for v in self.bbox], "kind": self.kind}


def _overlap_x(a, b) -> float:
    """Horizontal overlap as a share of the narrower box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    return max(0.0, w) / max(1e-6, min(a[2] - a[0], b[2] - b[0]))


def _text(page: fitz.Page, bbox) -> str:
    return " ".join(page.get_text("text", clip=fitz.Rect(bbox)).split())


def looks_like_chart_image(page: fitz.Page, bbox) -> bool:
    """Mostly white background and few flat colours: a chart or diagram, not a photo."""
    import numpy as np
    r = fitz.Rect(bbox)
    if r.width < CHART_MIN_SIZE[0] or r.height < CHART_MIN_SIZE[1]:
        return False
    pix = page.get_pixmap(dpi=72, clip=r)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    white = float((a.min(axis=2) > 235).mean())
    colours = len(np.unique((a // 32).reshape(-1, 3), axis=0))
    return white >= CHART_MIN_WHITE and colours <= CHART_MAX_COLOURS


def _short_or_heading(c: dict) -> bool:
    return c["class"] in HEADINGS | {"caption"} or c["bbox"][3] - c["bbox"][1] <= SHORT_LINE


_NUMCELL = re.compile(r"^[\s$()%,.\-\u2013\u2014\d]*$")
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")


def table_row_texts(page: fitz.Page, bbox) -> list[str]:
    """Search text of each table row that holds numbers: section label + row label + column header.
    A row with labels but no numbers ('Revenues', 'Global Banking & Markets') starts a section."""
    rows = merge_headers(page_rows(page, bbox))
    head = next((r for r in rows if len(_YEAR.findall(" ".join(r))) >= 2), None)
    header = " ".join(head) if head else ""
    out, section = [], ""
    for r in rows:
        if r is head:
            continue
        labels = [c for c in r if not _NUMCELL.match(c)]
        if not labels:
            continue
        if not any(_NUMCELL.match(c) and re.search(r"\d", c) for c in r):
            section = " ".join(labels)
            continue
        out.append(f"{section} {' '.join(labels)} {header}")
    return out


def _union(*boxes) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def page_regions(page: fitz.Page, boxes: list[dict]) -> list[Region]:
    """Regions of one page from its layout boxes (in reading order)."""
    pno = page.number + 1
    header = " ".join(_text(page, b["bbox"]) for b in boxes if b["class"] == "page-header")
    used: set[int] = set()          # boxes merged into a chart (its title and legend)
    out: list[Region] = []

    for i, b in enumerate(boxes):
        if b["class"] != "picture":
            continue
        bb, parts, title, merged = b["bbox"], [b["bbox"]], "", []
        above = [(j, c) for j, c in enumerate(boxes) if j != i and c["class"] in HEADINGS | TEXT
                 and _short_or_heading(c)
                 and 0 <= bb[1] - c["bbox"][3] <= TITLE_GAP and _overlap_x(bb, c["bbox"]) > 0.5]
        if above:
            j, c = max(above, key=lambda jc: jc[1]["bbox"][3])     # the closest one
            parts.append(c["bbox"]); merged.append(j); title = _text(page, c["bbox"])
        bottom = bb[3]
        for j, c in sorted(enumerate(boxes), key=lambda jc: jc[1]["bbox"][1]):
            if (j != i and c["class"] in {"caption"} | TEXT and _short_or_heading(c)
                    and 0 <= c["bbox"][1] - bottom <= LEGEND_GAP and _overlap_x(bb, c["bbox"]) > 0.5):
                parts.append(c["bbox"]); merged.append(j); bottom = c["bbox"][3]
        box = _union(*parts)
        text = _text(page, box)
        if len(_NUMBER.findall(text)) >= MIN_CHART_NUMBERS or looks_like_chart_image(page, bb):
            used.update(merged)
            out.append(Region(pno, box, "chart", title or heading_for(page, boxes, i, used), text, header))

    for i, b in enumerate(boxes):
        if i in used:
            continue
        if b["class"] == "table":
            out.append(Region(pno, list(b["bbox"]), "table", heading_for(page, boxes, i, used),
                              _text(page, b["bbox"]), header, rows=table_row_texts(page, b["bbox"]),
                              intro=table_intro(page, boxes, i)))
        elif b["class"] in TEXT:
            t = _text(page, b["bbox"])
            if t:
                out.append(Region(pno, list(b["bbox"]), "text", heading_for(page, boxes, i, used), t, header))
    return out


_INTRO = re.compile(r"\btables? (below|above)\b|\bfollowing tables?\b", re.I)


def table_intro(page: fitz.Page, boxes: list[dict], i: int) -> str:
    """The sentence that introduces table i: the closest paragraph above it in the same column that
    talks about a table ('The table below presents our average daily VaR.'). In a 10-K this sentence,
    not the table, often says what the table is: the three VaR tables on one page have identical rows."""
    tb = boxes[i]["bbox"]
    above = [c for c in boxes if c["class"] in TEXT and 0 <= tb[1] - c["bbox"][3] <= TITLE_GAP
             and _overlap_x(tb, c["bbox"]) > 0.5]
    if not above:
        return ""
    t = _text(page, max(above, key=lambda c: c["bbox"][3])["bbox"])
    return t if _INTRO.search(t) else ""


def heading_for(page: fitz.Page, boxes: list[dict], i: int, used: set[int]) -> str:
    """The heading that precedes box i in reading order, skipping chart titles. Sections run on
    across columns, so the heading may be in the previous column."""
    cands = [c for j, c in enumerate(boxes[:i]) if j not in used and c["class"] in HEADINGS]
    return _text(page, cands[-1]["bbox"]) if cands else ""


_KIND_WORDS = (("chart", re.compile(r"\b(chart|graph|figure)s?\b", re.I)),
               ("table", re.compile(r"\btables?\b|\bstatements? of (earnings|financial condition|"
                                    r"cash flows|comprehensive income|changes)", re.I)))


def kind_hint(question: str) -> str | None:
    """The kind of source a question names ('... in the X chart', 'per the Y table'), if exactly one."""
    kinds = [k for k, rx in _KIND_WORDS if rx.search(question)]
    return kinds[0] if len(kinds) == 1 else None


_ABBR = re.compile(r"\(([A-Z][A-Za-z&]{1,9})\)")


def _long_form(before: str, abbr: str) -> str | None:
    """Schwartz & Hearst (2003): the shortest run of words ending just before '(ABBR)' whose letters
    spell the abbreviation in order, its first letter starting a word."""
    s, a = before.rstrip(), [c for c in abbr.lower() if c.isalnum()]
    si = len(s) - 1
    for ai in range(len(a) - 1, -1, -1):
        while si >= 0 and (s[si].lower() != a[ai] or (ai == 0 and si > 0 and s[si - 1].isalnum())):
            si -= 1
        if si < 0:
            return None
        si -= 1
    long = s[s.rfind(" ", 0, si + 1) + 1:]
    return long if len(long.split()) <= len(a) + 3 else None


def glossary(texts: list[str]) -> dict[str, list[str]]:
    """Abbreviations the document defines ('return on average tangible common equity (ROTE)'):
    abbreviation token -> long-form tokens. Only abbreviations with at least two capitals."""
    out: dict[str, list[str]] = {}
    for t in texts:
        for m in _ABBR.finditer(t):
            ab = m.group(1)
            if sum(c.isupper() for c in ab) < 2:
                continue
            long = _long_form(t[max(0, m.start() - 120):m.start()], ab)
            if long:
                words = tokenize(long)
                if len(words) >= 2:
                    out.setdefault(ab.lower(), words)
    return out


class RegionIndex:
    """BM25 over regions. units="rows" (default): tables searched row by row, a table scoring as its
    best row. units="regions": every region searched whole (the 15 Dec pipeline, kept for ablations).

    Search text options, both off: each fixed some questions and broke others (16 Dec, values@3 of 61
    answerable questions, original / natural wording; baseline 59 / 51; next-steps plan Phase 4B):
      intro          a table's search units include the sentence introducing it (table_intro): 61 / 49.
                     The three VaR tables on p. 139 become distinct, but then outrank the VaR chart.
      abbreviations  an abbreviation the document defines and its long form match each other, in the
                     regions and in the query (glossary): 'AWM' finds 'Asset & Wealth Management': 58 / 50.
                     'ROE' -> 'return on equity' pulls in many paragraphs.
    Both: 60 / 52. Plural stemming had no effect (removed); a general cross-encoder reranker
    (bge-reranker-base) over the top 10-30 made it worse (best 58 / 48)."""

    def __init__(self, pdf: Path, regions: list[Region], units: str = "rows", intro: bool = False,
                 abbreviations: bool = False):
        if units not in UNITS:
            raise ValueError(f"units must be one of {UNITS}")
        self.pdf = Path(pdf)
        self.regions = regions
        self.units = units
        self.gloss = glossary([r.text for r in regions]) if abbreviations else {}
        self._long = {tuple(v): k for k, v in self.gloss.items()}
        texts: list[str] = []
        self.owner: list[int] = []          # search unit -> region index
        for i, r in enumerate(regions):
            r.search = tokenize(f"{r.header}\n{r.title}\n{r.text}")
            parts = r.rows if units == "rows" and r.kind == "table" and r.rows else [r.text]
            context = f"{r.header}\n{r.title}\n" + (f"{r.intro}\n" if intro and r.intro else "")
            for t in parts:
                texts.append(context + t)
                self.owner.append(i)
        self.bm25 = BM25([self.tokens(t) for t in texts], b=BM25_B_ROWS if units == "rows" else BM25_B,
                         tok=self.tokens)

    def tokens(self, text: str) -> list[str]:
        """tokenize, plus (abbreviations=True) the long form of each defined abbreviation and the
        abbreviation of each long form."""
        toks = tokenize(text)
        if self.gloss:
            extra = [w for t in toks for w in self.gloss.get(t, ())]
            for long, ab in self._long.items():
                n = len(long)
                if any(tuple(toks[j:j + n]) == long for j in range(len(toks) - n + 1)):
                    extra.append(ab)
            toks = toks + extra
        return toks

    @classmethod
    def load(cls, pdf: str | Path, units: str = "rows", intro: bool = False, abbreviations: bool = False,
             **kw) -> "RegionIndex":
        """Regions from the cached markdown layout of this PDF (built on first use)."""
        pix = PageIndex.load(pdf, mode="markdown", **kw)
        regions: list[Region] = []
        with fitz.open(pix.pdf) as doc:
            for pno, boxes in enumerate(pix.boxes or []):
                regions += page_regions(doc[pno], boxes)
        return cls(pix.pdf, regions, units=units, intro=intro, abbreviations=abbreviations)

    def __len__(self) -> int:
        return len(self.regions)

    def region_scores(self, query: str) -> list[float]:
        """One score per region: its best unit's BM25 score."""
        best = [0.0] * len(self.regions)
        for i, s in zip(self.owner, self.bm25.scores(query)):
            if s > best[i]:
                best[i] = s
        return best

    def search(self, query: str, k: int = 3, kind: str | None = None,
               table_slot: bool = False) -> list[tuple[Region, float]]:
        """Top-k (region, score), best first; only regions of `kind` if given. Regions that share
        no word with the query are left out. table_slot: if no table made the top k, the best table
        in the top TABLE_SLOT_WINDOW replaces the lowest-ranked paragraph (list stays in score order)."""
        scored = [(r, s) for r, s in zip(self.regions, self.region_scores(query))
                  if s > 0 and (kind is None or r.kind == kind)]
        scored.sort(key=lambda x: -x[1])
        top = scored[:k]
        if table_slot and not any(r.kind == "table" for r, _ in top):
            table = next((x for x in scored[:TABLE_SLOT_WINDOW] if x[0].kind == "table"), None)
            texts = [i for i, (r, _) in enumerate(top) if r.kind == "text"]
            if table and texts:          # replaces the lowest paragraph, never a chart
                top = sorted([x for i, x in enumerate(top) if i != texts[-1]] + [table], key=lambda x: -x[1])
        return [(r, round(s, 3)) for r, s in top]


def overlaps(a, b, min_share: float = 0.5) -> bool:
    """Boxes overlap by at least `min_share` of the smaller one's area."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h >= min_share * small
