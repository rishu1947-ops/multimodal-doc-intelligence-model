"""Deterministic chart derendering for vector (PDF-native) charts (report section 3.2, step 5).

Charts in digital filings are usually vector graphics, so the exact data is recoverable without a
model:
  - bars are filled rectangles; legend swatches map fill colour -> series name
  - printed data labels are in the text layer: a label inside a segment is that segment's value,
    a label just above a lone bar is that bar's value
  - category labels sit under the baseline (or left of horizontal bars)
  - lines are stroked polylines; the legend handle's stroke colour gives the series name
  - unlabelled values come from axis calibration: fit value = a*y + b on the tick labels, then
    measure bar ends / line vertices geometrically

`parse_vector_chart` returns a table in the derender schema plus provenance, or None when the
region doesn't look like a supported vector chart (pies, waterfalls, rasters); callers then fall
back to the VLM.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from statistics import median

import fitz

_NUM = re.compile(r"^[~≈]?\(?[+\-−–]?[$€£]?\s?\d[\d,]*(\.\d+)?\s?(%|x|bps|bn|mn|m|b|k)?\)?$", re.IGNORECASE)
_UNIT = re.compile(r"\(\s*([$€£]?\s?(?:bn|mn|billions?|millions?|thousands?|%|bps|\$|x)[^)]{0,12})\s*\)", re.IGNORECASE)


def parse_num(text: str) -> float | None:
    t = text.strip().replace("−", "-").replace("–", "-")
    if not _NUM.match(t):
        return None
    neg = (t.startswith("(") and t.endswith(")")) or "-" in t
    digits = re.sub(r"[^\d.]", "", t)
    try:
        v = float(digits)
    except ValueError:
        return None
    return -v if neg else v


def _is_year_like(text: str) -> bool:
    return bool(re.fullmatch(r"(19|20)\d\d[A-Za-z]?", text.strip()))


def _col(c) -> tuple | None:
    return tuple(round(v, 3) for v in c) if c else None


def _near_white(c) -> bool:
    return c is not None and min(c) > 0.94


# ---------------------------------------------------------------- extraction
def _text_objects(page: fitz.Page, clip: fitz.Rect) -> list[dict]:
    """One entry per text-drawing operation (page.get_texttrace). Charts draw each tick/data
    label as its own text object, so this keeps tightly packed or rotated labels apart, which
    span/word extraction does not. Kerning fragments (consecutive, same baseline, touching)
    are merged back together."""
    objs = []
    for e in page.get_texttrace():
        if e.get("type") == 3 or e.get("opacity", 1) == 0:   # invisible text (OCR layers)
            continue
        r = fitz.Rect(e["bbox"])
        if not r.intersects(clip) or not e["chars"]:
            continue
        txt = "".join(chr(c[0]) for c in e["chars"])
        objs.append({"text": txt, "rect": r, "size": e["size"], "dir": tuple(e["dir"]), "seq": e["seqno"],
                     "base": e["chars"][0][2][1]})
    objs.sort(key=lambda o: o["seq"])
    merged = []
    for o in objs:
        m = merged[-1] if merged else None
        if (m and m["dir"] == o["dir"] and abs(m["base"] - o["base"]) < 0.5 and abs(m["size"] - o["size"]) < 0.1
                and -0.5 <= o["rect"].x0 - m["rect"].x1 <= 0.15 * o["size"] and o["dir"] == (1.0, 0.0)):
            m["text"] += o["text"]
            m["rect"] = m["rect"] | o["rect"]
        else:
            merged.append(dict(o))
    return merged


def extract(page: fitz.Page, clip: fitz.Rect) -> dict:
    spans = []
    for o in _text_objects(page, clip):
        t = o["text"].strip()
        if not t:
            continue
        r = o["rect"]
        spans.append({"text": t, "rect": r, "cx": (r.x0 + r.x1) / 2, "cy": (r.y0 + r.y1) / 2,
                      "size": o["size"], "num": parse_num(t), "dir": o["dir"]})
    area = clip.width * clip.height
    fills, strokes = [], []
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if not r.intersects(clip):
            continue
        if d.get("fill") is not None and "f" in d["type"]:
            if r.width * r.height > 0.25 * area or _near_white(d["fill"]):
                continue
            if r.width < 0.8 or r.height < 0.8:
                continue
            fills.append({"rect": r, "color": _col(d["fill"]), "n_items": len(d["items"])})
        if d.get("color") is not None and "s" in d["type"]:
            pts = []
            for it in d["items"]:
                if it[0] == "l":
                    for p in it[1:3]:
                        if not pts or abs(pts[-1].x - p.x) > 0.01 or abs(pts[-1].y - p.y) > 0.01:
                            pts.append(p)
            strokes.append({"rect": r, "color": _col(d["color"]), "pts": pts, "width": d.get("width") or 1})
    return {"spans": spans, "fills": fills, "strokes": strokes, "clip": clip}


# ---------------------------------------------------------------- legend / title
def _legend(ex: dict) -> tuple[dict, set]:  # also marks legend spans in ex["legend_spans"]
    """colour -> series name, from swatch rects or short line handles with text to their right."""
    names, used = {}, set()
    texts = [s for s in ex["spans"] if s["num"] is None or _is_year_like(s["text"])]

    def text_right_of(r: fitz.Rect):
        cy = (r.y0 + r.y1) / 2
        best = None
        for s in texts:
            if -1 <= s["rect"].x0 - r.x1 <= 14 and abs(s["cy"] - cy) <= max(3.5, r.height):
                if best is None or s["rect"].x0 < best["rect"].x0:
                    best = s
        return best

    for i, f in enumerate(ex["fills"]):
        r = f["rect"]
        if r.width <= 26 and r.height <= 12 and 0.3 <= r.width / r.height <= 4:
            s = text_right_of(r)
            if s:
                names.setdefault(f["color"], s["text"])
                used.add(i)
                ex.setdefault("legend_spans", set()).add(id(s))
    for st in ex["strokes"]:
        r = st["rect"]
        if r.width <= 32 and r.height <= 2.5 and len(st["pts"]) <= 3:
            s = text_right_of(r)
            if s:
                names.setdefault(st["color"], s["text"])
                ex.setdefault("legend_spans", set()).add(id(s))
    return names, used


def _title_unit(ex: dict, top_of_plot: float) -> tuple[str, str]:
    cand = [s for s in ex["spans"] if s["cy"] < top_of_plot and s["num"] is None]
    if not cand:
        return "", ""
    big = max(s["size"] for s in cand)
    lines = sorted([s for s in cand if s["size"] >= big - 0.6], key=lambda s: (round(s["cy"]), s["cx"]))
    title = " ".join(s["text"] for s in lines)
    unit = ""
    for s in sorted(cand, key=lambda s: s["cy"]):
        m = _UNIT.search(s["text"])
        if m:
            unit = m.group(1).replace(" ", "")
            break
    title = _UNIT.sub("", title).strip()
    return title, unit


# ---------------------------------------------------------------- axis calibration
def _calibrate(ticks: list[dict], axis: str):
    """Linear map from page coordinate to value using tick labels (needs >= 2 distinct)."""
    if len(ticks) < 2:
        return None
    key = "cy" if axis == "y" else "cx"
    xs = [t[key] for t in ticks]
    vs = [t["num"] for t in ticks]
    if len(set(round(x, 1) for x in xs)) < 2:
        return None
    n = len(xs)
    mx, mv = sum(xs) / n, sum(vs) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    a = sum((x - mx) * (v - mv) for x, v in zip(xs, vs)) / sxx
    b = mv - a * mx
    resid = max(abs(a * x + b - v) for x, v in zip(xs, vs))
    span = max(vs) - min(vs) or 1
    if resid > 0.02 * span:      # ticks not linear (log axis, or not ticks at all)
        return None
    return lambda c: a * c + b


def _tick_column(spans: list[dict], side: str, bound: float) -> list[dict]:
    """Numeric labels stacked in a column left (or right) of the plot, aligned on one edge."""
    cand = [s for s in spans if s["num"] is not None and
            (s["rect"].x1 <= bound + 1 if side == "left" else s["rect"].x0 >= bound - 1)]
    groups = defaultdict(list)
    for s in cand:
        groups[round(s["rect"].x1 if side == "left" else s["rect"].x0)].append(s)
    best = max(groups.values(), key=len, default=[])
    return best if len(best) >= 2 else []


def _tick_row(spans: list[dict], bound: float) -> list[dict]:
    cand = [s for s in spans if s["num"] is not None and s["rect"].y0 >= bound - 1]
    groups = defaultdict(list)
    for s in cand:
        groups[round(s["cy"])].append(s)
    best = max(groups.values(), key=len, default=[])
    return best if len(best) >= 2 else []


# ---------------------------------------------------------------- bars
def _cluster(vals: list[float], tol: float) -> list[list[int]]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    groups, cur = [], []
    for i in order:
        if cur and vals[i] - vals[cur[-1]] > tol:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def _parse_bars(ex: dict, bars: list[dict], legend: dict, horizontal: bool):
    spans = ex["spans"]
    leg_ids = ex.get("legend_spans", set())
    # geometry in a "value axis" frame: for vertical bars value grows upward (smaller y)
    if horizontal:
        pos = lambda r: ((r.y0 + r.y1) / 2, r.y1 - r.y0)    # noqa: E731  category axis position, thickness
        lo = lambda r: r.x0                                  # noqa: E731  value-axis start
        hi = lambda r: r.x1                                  # noqa: E731  value-axis end
    else:
        pos = lambda r: ((r.x0 + r.x1) / 2, r.x1 - r.x0)    # noqa: E731
        lo = lambda r: r.y1
        hi = lambda r: r.y0

    thick = median(pos(b["rect"])[1] for b in bars)
    # stacks: same category position and same thickness
    stacks = _cluster([pos(b["rect"])[0] for b in bars], tol=max(0.5, 0.15 * thick))
    stacks = [[bars[i] for i in g] for g in stacks]
    stacked = any(len(g) > 1 for g in stacks)

    # category labels
    if horizontal:
        left = min(b["rect"].x0 for b in bars)
        cat_spans = [s for s in spans if s["rect"].x1 <= left + 2 and id(s) not in leg_ids and
                     (s["num"] is None or _is_year_like(s["text"]))]
    else:
        base = max(b["rect"].y1 for b in bars)
        cat_spans = [s for s in spans if base - 1 <= s["rect"].y0 <= base + 45 and id(s) not in leg_ids and
                     (s["num"] is None or _is_year_like(s["text"]))]
    if not cat_spans:
        return None
    key = "cy" if horizontal else "cx"
    stack_pos = [median(pos(b["rect"])[0] for b in g) for g in stacks]
    if not horizontal:
        # drop captions under the axis (e.g. 'As % of ... Net Revenues'): text whose horizontal
        # extent covers the centres of two or more other candidate labels
        def covers(c):
            return sum(o is not c and c["rect"].x0 <= o["cx"] <= c["rect"].x1 for o in cat_spans)
        cat_spans = [c for c in cat_spans if covers(c) < 2] or cat_spans
    # grouped bars: several stacks share one category label, so assign stacks to nearest label
    assign = []
    for p in stack_pos:
        s = min(cat_spans, key=lambda s: abs(s[key] - p))
        assign.append(s)
    labels_in_order = []
    for s in sorted({id(s): s for s in assign}.values(), key=lambda s: s[key]):
        labels_in_order.append(s)
    cats = [s["text"] for s in labels_in_order]
    cat_index = {id(s): i for i, s in enumerate(labels_in_order)}

    # value-axis calibration for unlabelled bars
    if horizontal:
        cal = _calibrate(_tick_row(spans, max(b["rect"].y1 for b in bars)), "x")
    else:
        cal = _calibrate(_tick_column(spans, "left", min(b["rect"].x0 for b in bars)), "y")

    used_spans = set()

    def label_inside(r):
        best = None
        for j, s in enumerate(spans):
            if s["num"] is not None and j not in used_spans and r.contains(fitz.Point(s["cx"], s["cy"])):
                if best is None or abs(s["cy"] - (r.y0 + r.y1) / 2) < abs(spans[best]["cy"] - (r.y0 + r.y1) / 2):
                    best = j
        return best

    def label_beyond(r):
        best = None
        for j, s in enumerate(spans):
            if s["num"] is None or j in used_spans:
                continue
            if horizontal:
                ok = 0 <= s["rect"].x0 - r.x1 <= 25 and abs(s["cy"] - (r.y0 + r.y1) / 2) <= max(3, r.height / 2)
                d = s["rect"].x0 - r.x1
            else:
                ok = 0 <= r.y0 - s["rect"].y1 <= 25 and abs(s["cx"] - (r.x0 + r.x1) / 2) <= max(4, r.width * 0.6)
                d = r.y0 - s["rect"].y1
            if ok and (best is None or d < best[1]):
                best = (j, d)
        return best[0] if best else None

    def label_beside(r):
        """Callout printed just right of a segment (e.g. '~$2.26' beside a thin top segment)."""
        best = None
        for j, s in enumerate(spans):
            if s["num"] is None or j in used_spans:
                continue
            d = s["rect"].x0 - r.x1
            if 0 <= d <= 25 and r.y0 - 4 <= s["cy"] <= r.y1 + 4 and (best is None or d < best[1]):
                best = (j, d)
        return best[0] if best else None

    colours = Counter(b["color"] for b in bars)
    single_series = not legend or not any(c in legend for c in colours)
    series_vals: dict = defaultdict(lambda: [None] * len(cats))
    n_printed = n_est = 0
    for g, lab in zip(stacks, assign):
        ci = cat_index[id(lab)]
        segs = sorted(g, key=lambda b: lo(b["rect"]), reverse=not horizontal)
        for b in segs:
            r = b["rect"]
            j = label_inside(r)
            if j is None and len(segs) == 1:
                j = label_beyond(r)
            if j is None and not horizontal:
                j = label_beside(r)
            if j is not None:
                used_spans.add(j)
                val, n_printed = spans[j]["num"], n_printed + 1
            elif cal is not None:
                val, n_est = round(cal(hi(r)) - cal(lo(r)), 4), n_est + 1
            else:
                val = None
            name = "__single__" if single_series else legend.get(b["color"], f"series {b['color']}")
            if series_vals[name][ci] is None:
                series_vals[name][ci] = val
    if not series_vals:
        return None
    ctype = "hbar" if horizontal else ("stacked_bar" if stacked else
                                       ("grouped_bar" if len(series_vals) > 1 else "bar"))
    order = list(legend.values())
    series = sorted(series_vals.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99)
    return ctype, cats, series, {"printed": n_printed, "estimated": n_est}


# ---------------------------------------------------------------- lines
def _parse_lines(ex: dict, lines: list[dict], legend: dict, bars_present: bool):
    spans = ex["spans"]
    plot_bottom = max(max(p.y for p in l["pts"]) for l in lines)
    plot_left = min(min(p.x for p in l["pts"]) for l in lines)
    plot_right = max(max(p.x for p in l["pts"]) for l in lines)
    leg_ids = ex.get("legend_spans", set())
    cat_spans = [s for s in spans if s["rect"].y0 >= plot_bottom - 1 and id(s) not in leg_ids
                 and (s["num"] is None or _is_year_like(s["text"]))
                 and plot_left - 25 <= s["cx"] <= plot_right + 25]
    if len(cat_spans) < 2:
        return None
    row = Counter(round(s["cy"] / 3) for s in cat_spans).most_common(1)[0][0]
    cat_spans = sorted([s for s in cat_spans if round(s["cy"] / 3) == row], key=lambda s: s["cx"])
    cats = [s["text"] for s in cat_spans]
    side = "right" if bars_present else "left"
    bound = plot_right if side == "right" else plot_left
    cal = _calibrate(_tick_column(spans, side, bound), "y")
    if cal is None and side == "right":
        cal = _calibrate(_tick_column(spans, "left", plot_left), "y")
    spacing = median(b["cx"] - a["cx"] for a, b in zip(cat_spans, cat_spans[1:])) if len(cat_spans) > 1 else 50
    used = set()
    series, n_printed, n_est = [], 0, 0
    for ln in lines:
        vals = []
        for s in cat_spans:
            v = min(ln["pts"], key=lambda p: abs(p.x - s["cx"]))
            if abs(v.x - s["cx"]) > spacing * 0.35:
                vals.append(None)
                continue
            # printed label just above the vertex
            best = None
            for j, t in enumerate(spans):
                if t["num"] is None or j in used:
                    continue
                if abs(t["cx"] - v.x) <= 8 and 0 <= v.y - t["rect"].y1 <= 12:
                    d = v.y - t["rect"].y1
                    if best is None or d < best[1]:
                        best = (j, d)
            if best is not None:
                used.add(best[0])
                vals.append(spans[best[0]]["num"])
                n_printed += 1
            elif cal is not None:
                vals.append(round(cal(v.y), 4))
                n_est += 1
            else:
                vals.append(None)
        series.append((legend.get(ln["color"], "__single__" if len(lines) == 1 else f"series {ln['color']}"), vals,
                       side == "right"))
    return cats, series, {"printed": n_printed, "estimated": n_est}


# ---------------------------------------------------------------- entry point
def parse_vector_chart(page: fitz.Page, clip) -> dict | None:
    clip = fitz.Rect(clip)
    ex = extract(page, clip)
    legend, swatch_ids = _legend(ex)
    bars = [f for i, f in enumerate(ex["fills"]) if i not in swatch_ids and f["n_items"] <= 2]
    lines = [s for s in ex["strokes"] if len(s["pts"]) >= 3 and s["rect"].width > 0.3 * clip.width]
    result_series, cats, ctype, prov = [], None, None, {}

    if len(bars) >= 2:
        # orientation: bars share a common baseline (vertical) or a common left edge (horizontal)
        vb = Counter(round(b["rect"].y1) for b in bars).most_common(1)[0][1]
        hb = Counter(round(b["rect"].x0) for b in bars).most_common(1)[0][1]
        horizontal = hb > vb
        edge = (lambda r: r.x0) if horizontal else (lambda r: r.y1)
        base = Counter(round(edge(b["rect"])) for b in bars).most_common(1)[0][0]
        stack_key = (lambda r: round((r.y0 + r.y1) / 2)) if horizontal else (lambda r: round((r.x0 + r.x1) / 2))
        all_pos = {stack_key(b["rect"]) for b in bars}
        grounded = {stack_key(b["rect"]) for b in bars if abs(edge(b["rect"]) - base) <= 1.5}
        extreme = (min if horizontal else max)(edge(b["rect"]) for b in bars)
        on_bottom = abs(extreme - base) <= 1.5  # baseline is the plot floor, not a chance alignment
        bars = [b for b in bars if stack_key(b["rect"]) in grounded]
        if len(grounded) < 2 or len(grounded) < 0.5 * len(all_pos) or not on_bottom:
            bars = []
    else:
        bars = []
    if bars:
        # floating bars that are neither stacked nor on a baseline -> waterfall; unsupported
        out = _parse_bars(ex, bars, legend, horizontal)
        if out is None:
            return None
        ctype, cats, bseries, prov = out
        result_series += [{"name": n, "values": v} for n, v in bseries]
    if lines:
        out = _parse_lines(ex, lines, legend, bars_present=bool(bars))
        if out is not None:
            lcats, lseries, lprov = out
            if cats is None:
                cats, ctype, prov = lcats, "line", lprov
            else:
                ctype = "combo"
                prov = {k: prov.get(k, 0) + lprov.get(k, 0) for k in ("printed", "estimated")}
            for n, v, right in lseries:
                s = {"name": n, "values": v}
                if right and ctype == "combo":
                    s["axis"] = "right"
                result_series.append(s)
    if not result_series or not cats:
        return None
    if sum(v is not None for s in result_series for v in s["values"]) < 2:
        return None
    top = min([b["rect"].y0 for b in bars] + [min(p.y for p in l["pts"]) for l in lines] +
              [s["rect"].y0 for s in ex["spans"] if s["num"] is not None and s["rect"].y0 > clip.y0 + 25] or [clip.y1])
    title, unit = _title_unit(ex, top)
    unnamed = [s for s in result_series if s["name"] == "__single__" or s["name"].startswith("series (")]
    for s in unnamed:
        if s["name"] == "__single__" or len(unnamed) == 1:
            s["name"] = title or "value"
    return {"title": title, "unit": unit, "type": ctype, "x": cats, "series": result_series,
            "_provenance": {"method": "vector", **prov}}
