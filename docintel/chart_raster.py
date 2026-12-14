"""Raster line charts -> data table, by measuring pixels (report section 4: "raster charts").

Some charts in a filing are embedded images: no text layer and no drawings, so chart_vector has
nothing to parse, and the plain VLM estimate is poor (it guessed the 2025 Goldman value as ~300 when
the line ends at 375). The geometry, however, is easy to measure exactly:

  1. horizontal gridlines  -> y pixel positions of the tick values (evenly spaced)
  2. tick labels           -> read by the VLM (reading printed text is what it is good at),
                              accepted only if they form an arithmetic sequence with one label per
                              gridline; then value = a + b * y_pixel is an exact linear calibration
  3. line pixels           -> everything inked inside the plot box that is not a gridline
  4. series                -> by colour; series of the same colour (solid / dotted / dashed) are
                              told apart by how much of their length is inked, measured on the
                              legend samples and on the plotted lines
  5. x positions           -> the x-axis label blobs below the plot. Point labels (Dec-20 .. Dec-25)
                              give the value at the label; labels between vertical gridlines
                              ("First Quarter") give the high / low / last value of each interval.

Anything that does not fit these checks returns None, so the caller falls back to the VLM.
"""
from __future__ import annotations

import io
import itertools
import math
import re

import fitz
import numpy as np
from PIL import Image

LABEL_PROMPT = (
    "Read the printed text of this chart. Reply with exactly these five lines and nothing else:\n"
    "TITLE: <chart title, or none>\n"
    "UNIT: <unit of the y-axis, e.g. $, $ in millions, %, or none>\n"
    "Y: <every y-axis tick label from top to bottom, separated by commas>\n"
    "X: <every x-axis label from left to right, separated by ' | '>\n"
    "LEGEND: <every legend entry from left to right, separated by ' | ', or none>"
)


# ---------------------------------------------------------------- image
def chart_image(page: fitz.Page, clip: fitz.Rect) -> np.ndarray:
    """RGB array of the chart. An embedded image covering the region is used at its native
    resolution (clean, no page text); otherwise the region is rendered at 4x."""
    best, best_area = None, 0.0
    for info in page.get_images(full=True):
        try:
            r = page.get_image_bbox(info)
        except Exception:  # noqa: BLE001
            continue
        inter = r & clip
        if r.is_empty or inter.is_empty:
            continue
        if inter.get_area() > 0.6 * r.get_area() and r.get_area() > best_area:
            best, best_area = info[0], r.get_area()
    if best is not None:
        data = page.parent.extract_image(best)
        im = Image.open(io.BytesIO(data["image"]))
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[-1])
            im = bg
        return np.asarray(im.convert("RGB")).astype(np.int16)
    pix = page.get_pixmap(clip=clip, matrix=fitz.Matrix(4, 4), alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3).astype(np.int16)


def to_png(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- labels
def _num(s: str) -> float | None:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").replace("−", "-")
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def parse_labels(text: str) -> dict:
    """The VLM's five-line reply -> {title, unit, y: [floats], x: [str], legend: [str]}."""
    out = {"title": "", "unit": "", "y": [], "x": [], "legend": []}
    for line in text.splitlines():
        m = re.match(r"\s*\**(TITLE|UNIT|Y|X|LEGEND)\**\s*:\s*(.*)$", line, re.I)
        if not m:
            continue
        key, val = m.group(1).lower(), m.group(2).strip()
        if val.lower() in ("none", "n/a", "-", "") or val.startswith("<"):   # '<' = template echoed
            continue
        if key == "y":
            # '1,000, 500, 0': items are separated by ', ' (a thousands comma has no space)
            sep = r"[,;]\s+" if re.search(r"[,;]\s", val) else (r"\s+" if " " in val.strip() else r"[,;]")
            nums = [_num(v) for v in re.split(sep, val)]
            out["y"] = [v for v in nums if v is not None]
        elif key in ("x", "legend"):
            out[key] = [v.strip() for v in val.split("|") if v.strip()]
        else:
            out[key] = val
    return out


# ---------------------------------------------------------------- geometry
def _runs(flags: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Index runs [start, end] of True values, joining runs separated by <= max_gap Falses."""
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return []
    runs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev - 1 > max_gap:
            runs.append((int(s), int(prev)))
            s = i
        prev = i
    runs.append((int(s), int(prev)))
    return runs


def gridlines(ink: np.ndarray, axis: int, min_frac: float = 0.5,
              lo: int | None = None, hi: int | None = None) -> list[int]:
    """Centres of rows (axis=1) or columns (axis=0) that are inked over min_frac of their length.
    lo/hi restrict the measured span (e.g. columns are measured only between the top and bottom
    gridline, so the x-axis labels don't count)."""
    sub = ink if lo is None else (ink[:, lo:hi + 1] if axis == 1 else ink[lo:hi + 1, :])
    frac = sub.mean(axis=axis)
    return [round((a + b) / 2) for a, b in _runs(frac > min_frac)]


def evenly_spaced(pos: list[int], tol: float = 0.04) -> bool:
    if len(pos) < 3:
        return False
    d = np.diff(pos)
    return bool(np.all(np.abs(d - np.median(d)) <= max(2.0, tol * np.median(d))))


def calibrate(grid_y: list[int], labels: list[float]) -> tuple[float, float] | None:
    """(a, b) with value = a + b * y, if the labels are an arithmetic sequence with one label per
    gridline (top to bottom; an ascending list is reversed)."""
    if len(labels) != len(grid_y) or len(labels) < 3:
        return None
    if labels[0] < labels[-1]:
        labels = labels[::-1]
    d = np.diff(labels)
    if np.any(d >= 0) or np.any(np.abs(d - d.mean()) > 1e-6 * max(1.0, abs(d.mean()))):
        return None
    b, a = np.polyfit(np.asarray(grid_y, float), np.asarray(labels, float), 1)
    return float(a), float(b)


# ---------------------------------------------------------------- series
def hue_deg(a: np.ndarray) -> np.ndarray:
    """Hue in degrees (0-360) of an RGB array."""
    r, g, b = (a[..., k].astype(float) for k in range(3))
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    d = np.where(mx - mn == 0, 1, mx - mn)
    h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))
    return h * 60.0


def colour_classes(a: np.ndarray, line: np.ndarray, min_share: float = 0.06) -> list[float | None]:
    """Series colours among the line pixels: a hue in degrees, or None for black / grey lines.
    Classes are hues, not RGB values, so a line and its lighter anti-aliased or dotted pixels
    stay one class."""
    sat = a.max(axis=2) - a.min(axis=2)
    total = line.sum()
    out: list[float | None] = []
    chrom = line & (sat > 30)
    if chrom.sum() >= min_share * total:
        h = hue_deg(a)[chrom]
        counts, _ = np.histogram(h, bins=36, range=(0, 360))
        taken = np.zeros(36, bool)
        for k in np.argsort(-counts):
            if counts[k] < min_share * total or taken[k]:
                continue
            near = [(k + d) % 36 for d in (-2, -1, 0, 1, 2)]
            if counts[near].sum() < min_share * total:
                continue
            taken[near] = True
            sel = h[np.isin((h // 10).astype(int) % 36, near)]
            out.append(float(np.degrees(np.arctan2(np.sin(np.radians(sel)).mean(),
                                                   np.cos(np.radians(sel)).mean())) % 360))
    if (line & (sat <= 15)).sum() >= max(min_share, 0.25 if out else 0) * total:
        out.append(None)
    return out


def class_mask(a: np.ndarray, hue: float | None) -> np.ndarray:
    gray = a.mean(axis=2)
    sat = a.max(axis=2) - a.min(axis=2)
    if hue is None:
        return (sat <= 20) & (gray < 170)
    dh = np.abs((hue_deg(a) - hue + 180) % 360 - 180)
    return (sat > 15) & (dh < 25) & (gray < 235)


def style_of(mask: np.ndarray, y: float, x0: int, x1: int, step: int, tol: int = 2) -> tuple[float, float]:
    """Follow a line from (x0, y) towards x1 and return (coverage, thickness): the share of columns
    with an inked pixel within tol of the predicted y, and the mean vertical run there.
    Solid lines have coverage ~1, dashed ~0.6-0.8, dotted ~0.3-0.6."""
    hit, n, thick, yp, slope = 0, 0, [], y, 0.0
    last_hit_y, last_hit_x = y, x0
    for x in range(x0, x1, step):
        if not 0 <= x < mask.shape[1]:
            break
        col = mask[:, x]
        lo, hi = int(max(0, yp - tol - 1)), int(min(mask.shape[0] - 1, yp + tol + 1))
        found = [(a, b) for a, b in _runs(col[lo:hi + 1])]
        n += 1
        if found:
            a, b = min(found, key=lambda r: abs(lo + (r[0] + r[1]) / 2 - yp))
            yc = lo + (a + b) / 2
            hit += 1
            thick.append(b - a + 1)
            if x != last_hit_x:
                slope = 0.7 * slope + 0.3 * (yc - last_hit_y) / (x - last_hit_x)
            last_hit_y, last_hit_x = yc, x
            yp = yc + slope * step
        else:
            yp += slope * step
    return (hit / n if n else 0.0), (float(np.mean(thick)) if thick else 0.0)


def column_clusters(mask: np.ndarray, x: int, half: int = 2) -> list[float]:
    """Centres (y) of separate inked runs in columns x-half..x+half."""
    lo, hi = max(0, x - half), min(mask.shape[1], x + half + 1)
    col = mask[:, lo:hi].any(axis=1)
    return [(a + b) / 2 for a, b in _runs(col, max_gap=1)]


def track_lines(mask: np.ndarray, styles: list[tuple[float, float]], x0: int, x1: int,
                max_miss: int = 80, vertices: list[float] | None = None) -> list[np.ndarray] | None:
    """Follow several lines drawn in one colour (told apart only by dash style) across the plot.

    Start at the column where all lines are present and furthest apart, name them there by
    comparing each line's coverage/thickness with the legend samples, then walk left and right,
    predicting each line's next y from its recent slope; dash and dot gaps are bridged and
    filled by linear interpolation. vertices (the x-tick positions of a line chart) are where the
    lines may bend: the slope history is dropped there. Returns one y-per-column array per style
    (NaN outside)."""
    vset = {int(round(v)) for v in vertices or []}
    n = len(styles)
    W = mask.shape[1]
    clusters = {c: column_clusters(mask, c, half=0) for c in range(x0, x1 + 1)}
    best = None
    for c in range(x0 + 5, x1 - 5):
        cl = clusters[c]
        if len(cl) == n:
            sep = float(np.min(np.diff(sorted(cl)))) if n > 1 else 99.0
            if best is None or sep > best[0]:
                best = (sep, c)
    if best is None or best[0] < 5:
        return None
    c = best[1]
    cl = sorted(clusters[c])
    feats = []
    for y in cl:
        fw = style_of(mask, y, c, min(W, c + 45), 1)
        bw = style_of(mask, y, c, max(-1, c - 45), -1)
        feats.append(((fw[0] + bw[0]) / 2, max(fw[1], bw[1])))
    perm = min(itertools.permutations(range(n)),
               key=lambda p: sum(abs(feats[p[i]][0] - st[0]) + 0.15 * abs(feats[p[i]][1] - st[1])
                                 for i, st in enumerate(styles)))
    runs_at = {x: [((a + b) / 2, b - a + 1) for a, b in _runs(mask[:, x], max_gap=1)]
               for x in range(x0, x1 + 1)}
    line_w = max(st[1] for st in styles)
    ys = np.full((n, W), np.nan)
    for i in range(n):
        ys[i, c] = cl[perm[i]]
    for step in (1, -1):
        obs = [[(c, cl[perm[i]])] for i in range(n)]
        x = c + step
        while x0 <= x <= x1:
            if x in vset:
                obs = [o[-1:] for o in obs]
            preds, tols = [], []
            for o in obs:
                # slope from the last 40 columns: a single dash (~8 px) is too short to fit
                pts = [p for p in o[-40:] if abs(p[0] - x) <= 40] or o[-1:]
                slope = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0] if len(pts) >= 3 else 0.0
                gap = abs(x - o[-1][0])
                preds.append(o[-1][1] + slope * gap)
                tols.append(2.5 + 0.15 * gap if gap <= max_miss else -1)
            cands = runs_at[x]

            def dist(j: int, y: float) -> float:
                """Distance from a prediction to a run; a thick run (lines on top of each other)
                may hold its line anywhere inside it."""
                yc, h = cands[j]
                return max(0.0, abs(yc - y) - max(0.0, (h - line_w) / 2))
            # joint assignment: each line takes a run near its prediction or none; a run is shared
            # only if it is thick enough to be two lines drawn on top of each other
            best, best_cost = None, math.inf
            for assign in itertools.product(range(-1, len(cands)), repeat=n):
                cost = 0.0
                for i, j in enumerate(assign):
                    if j < 0:
                        cost += max(tols[i], 0) + 0.5
                    elif dist(j, preds[i]) > tols[i]:
                        cost = math.inf
                        break
                    else:
                        cost += dist(j, preds[i])
                if cost == math.inf:
                    continue
                shared_ok = True
                for j in set(assign):
                    who = [i for i, jj in enumerate(assign) if jj == j]
                    if j >= 0 and len(who) > 1 and cands[j][1] < 1.6 * line_w and \
                            max(preds[i] for i in who) - min(preds[i] for i in who) > 3:
                        shared_ok = False       # two separate lines can't both own a thin run
                if not shared_ok:
                    continue
                for j, (yc, h) in enumerate(cands):
                    who = assign.count(j)
                    if who > 1 and h < 1.6 * line_w:
                        cost += 2.0             # prefer one line per thin run ...
                    if who == 0 and any(dist(j, preds[i]) <= tols[i] for i in range(n)):
                        cost += 1.5             # ... and no nearby run left without a line
                if cost < best_cost:
                    best, best_cost = assign, cost
            for i, j in enumerate(best or ()):
                if j < 0:
                    continue
                yc, h = cands[j]
                if list(best).count(j) > 1 or h > 1.6 * line_w:
                    # lines drawn over each other: the run's centre is no one's position; keep the
                    # prediction (inside the run) and don't let it steer the slope
                    ys[i, x] = min(max(preds[i], yc - h / 2), yc + h / 2)
                else:
                    ys[i, x] = yc
                    obs[i].append((x, yc))
            x += step
    tracks = []
    for i in range(n):
        idx = np.flatnonzero(~np.isnan(ys[i]))
        if idx.size < 2:
            return None
        full = np.interp(np.arange(W, dtype=float), idx, ys[i, idx])
        full[:idx[0]] = np.nan
        full[idx[-1] + 1:] = np.nan
        tracks.append(full)

    # after two lines have run together, the slopes alone can't say which is which: compare the
    # dash pattern on the stretch after they separate with the legend, and swap if it fits better
    def cover(tr, a, b):
        xs = [x for x in range(a, min(b, x1)) if not np.isnan(tr[x])]
        if len(xs) < 10:
            return None
        return float(np.mean([mask[max(0, int(round(tr[x])) - 1):int(round(tr[x])) + 2, x].any()
                              for x in xs]))
    def maybe_swap(i: int, k: int, a: int, b: int, part: slice) -> None:
        ci, ck = cover(tracks[i], a, b), cover(tracks[k], a, b)
        if ci is None or ck is None:
            return
        keep = abs(ci - styles[i][0]) + abs(ck - styles[k][0])
        swap = abs(ci - styles[k][0]) + abs(ck - styles[i][0])
        if swap < keep - 0.1:
            t = tracks[i][part].copy()
            tracks[i][part] = tracks[k][part]
            tracks[k][part] = t

    for i, k in itertools.combinations(range(n), 2):
        close = np.abs(tracks[i] - tracks[k]) <= 2
        for _, e in _runs(np.nan_to_num(close, nan=0).astype(bool)):
            if e + 15 < x1:                  # compare on the stretch after the lines separate
                maybe_swap(i, k, e + 3, e + 60, slice(e + 1, None))
    return tracks


def tracks_fit_styles(mask: np.ndarray, tracks: list[np.ndarray], styles: list[tuple[float, float]],
                      cuts: list[float]) -> bool:
    """Check every tracked line, segment by segment (between consecutive x ticks), against its
    legend style: a solid line must be inked along nearly all of the segment, a dashed or dotted
    one about as much as its legend sample. Stretches where lines lie on top of each other prove
    nothing and are skipped. A track that wandered onto another line fails, and then the whole
    chart is refused: identities would be unreliable elsewhere too."""
    cuts = [int(round(c)) for c in cuts]
    near = 2.5 * max(st[1] for st in styles)
    for i, (tr, st) in enumerate(zip(tracks, styles)):
        odd = 0
        for a, b in zip(cuts[:-1], cuts[1:]):
            hits = []
            for x in range(a + 3, b - 2):
                if np.isnan(tr[x]):
                    continue
                if any(k != i and not np.isnan(o[x]) and abs(o[x] - tr[x]) < near for k, o in enumerate(tracks)):
                    continue
                y = int(round(tr[x]))
                hits.append(mask[max(0, y - 1):y + 2, x].any())
            if len(hits) < max(10, 0.3 * (b - a)):
                continue
            cov = float(np.mean(hits))
            if (st[0] >= 0.9 and cov < 0.8) or (st[0] < 0.9 and cov < st[0] - 0.3):
                return False
            # closer to another line's dash pattern than to its own: probably that other line.
            # One such segment is tolerated (next to a merge the measurement is noisy), two are not
            if any(abs(cov - o[0]) + 0.05 < abs(cov - st[0]) for k, o in enumerate(styles)
                   if k != i and abs(o[0] - st[0]) > 0.12):
                odd += 1
                if odd >= 2:
                    return False
    return True


# ---------------------------------------------------------------- main
def digitize(a: np.ndarray, labels: dict) -> dict | None:
    """RGB array + labels read from the chart -> derender table, or None if the chart doesn't fit."""
    H, W, _ = a.shape
    gray = a.mean(axis=2)
    sat = a.max(axis=2) - a.min(axis=2)
    ink = (gray < 200) | (sat > 40)

    hy = gridlines(ink, axis=1)
    if not evenly_spaced(hy):
        return None
    cal = calibrate(hy, labels.get("y") or [])
    if cal is None:
        return None
    ca, cb = cal
    top, bottom = hy[0], hy[-1]
    # plot x extent: the median extent of the gridlines (one row alone may touch a tick label)
    ext = [max(_runs(ink[y - 1:y + 2].any(axis=0), max_gap=3), key=lambda r: r[1] - r[0]) for y in hy]
    x0, x1 = int(np.median([e[0] for e in ext])), int(np.median([e[1] for e in ext]))
    vx = [c for c in gridlines(ink, axis=0, lo=top, hi=bottom) if x0 - 3 <= c <= x1 + 3]
    snap = max(5, int(0.015 * W))            # y-axis tick marks can stick out past the frame
    if vx and vx[0] - x0 <= snap:
        x0 = vx[0]
    if vx and x1 - vx[-1] <= snap:
        x1 = vx[-1]

    # line pixels: inked, inside the plot box, not on a gridline (unless clearly another colour)
    grid_col = np.median(a[hy[len(hy) // 2], x0:x1 + 1], axis=0)
    off_grid = np.linalg.norm(a - grid_col, axis=2) > 60
    on_grid = np.zeros((H, W), bool)
    for y in hy:
        on_grid[max(0, y - 1):y + 2, :] = True
    for x in vx:
        on_grid[:, max(0, x - 1):x + 2] = True
    plot = np.zeros((H, W), bool)
    plot[max(0, top - 4):min(H, bottom + 2), x0 + 1:x1] = True
    line = ink & plot & (~on_grid | off_grid)
    if line.sum() < 50:
        return None

    classes = colour_classes(a, line)
    if not classes:
        return None
    cmask = [class_mask(a, h) for h in classes]
    names = labels.get("legend") or []
    n_series = max(len(names), 1)

    # legend samples: line-coloured strokes below the x labels (text is not line-coloured)
    leg_feats: list[tuple[float, float, int, float]] = []    # (x, coverage, class, thickness)
    below = np.zeros((H, W), bool)
    below[bottom + 4:, :] = True
    for k, cm in enumerate(cmask):
        m = below & cm
        if classes[k] is None:              # black legend text would look like a black stroke
            continue
        for ra, rb in _runs(m.any(axis=1), max_gap=2):
            band = m[ra:rb + 1]
            for sa, sb in _runs(band.any(axis=0), max_gap=15):
                if sb - sa < 15:
                    continue
                cover = band[:, sa:sb + 1].any(axis=0).mean()
                thick = band[:, sa:sb + 1].sum(axis=0)
                leg_feats.append(((sa + sb) / 2, float(cover), k, float(thick[thick > 0].mean())))
    leg_feats.sort(key=lambda f: f[0])

    # series masks and their style. With several series the legend decides: samples of different
    # colours -> one colour per series; samples of one colour -> told apart by dash style;
    # anything else (no legend found) -> names can't be matched to lines, so refuse
    series: list[dict] = []
    leg_cls = [f[2] for f in leg_feats]
    if n_series == 1:
        k = max(range(len(classes)), key=lambda c: (line & cmask[c]).sum())
        series.append({"name": names[0] if names else "series 1", "mask": line & cmask[k], "style": None})
    elif len(leg_feats) == n_series and len(set(leg_cls)) == n_series:
        for i, k in enumerate(leg_cls):
            series.append({"name": names[i], "mask": line & cmask[k], "style": None})
    elif len(leg_feats) == n_series and len(set(leg_cls)) == 1:
        m = line & cmask[leg_cls[0]]
        for i, f in enumerate(leg_feats):
            series.append({"name": names[i], "mask": m, "style": (f[1], f[3])})
    else:
        return None

    # only line charts: a bar or area fill gives tall runs in every column it covers
    for sr in series:
        heights = [b - a + 1 for c in range(x0 + 1, x1, 3) for a, b in _runs(sr["mask"][:, c], max_gap=1)]
        if not heights or np.median(heights) > max(8, 0.08 * (bottom - top)):
            return None

    def value(y: float) -> float:
        return ca + cb * y

    res = 10 ** math.floor(math.log10(abs(cb))) if cb else 1   # one pixel, rounded down to 10^k
    rnd = (lambda v: round(v, max(0, -int(math.log10(res))))) if res < 1 else (lambda v: round(v))

    # x positions: tick marks under the axis, else the centres of the label blobs
    xl = labels.get("x") or []
    ticks = [(p + q) / 2 for p, q in _runs(ink[bottom + 2:bottom + 5].all(axis=0))
             if q - p <= 5 and x0 - 3 <= (p + q) / 2 <= x1 + 3]
    blobs = []
    below_rows = ink[bottom + 2:min(H, bottom + 2 + max(16, (bottom - top) // 5))]
    row_runs = _runs(below_rows.any(axis=1))
    if row_runs:
        ra, rb = max(row_runs[:2], key=lambda r: r[1] - r[0])   # the text line, not the tick marks
        band = below_rows[ra:rb + 1]
        blobs = [(p + q) / 2 for p, q in _runs(band.any(axis=0), max_gap=max(4, rb - ra + 1))
                 if x0 - 15 <= (p + q) / 2 <= x1 + 15]
    points = ticks if len(ticks) == len(xl) else blobs
    def bridge(mask: np.ndarray, x: int, reach: int = max(8, W // 25)) -> list[float]:
        """y at x interpolated between the nearest inked columns on both sides (within reach)."""
        left = next((c for c in range(x - 1, max(x0, x - reach), -1) if mask[:, c].any()), None)
        right = next((c for c in range(x + 1, min(x1, x + reach)) if mask[:, c].any()), None)
        if left is None or right is None:
            return []
        yl = float(np.mean(column_clusters(mask, left, half=0)))
        yr = float(np.mean(column_clusters(mask, right, half=0)))
        return [yl + (yr - yl) * (x - left) / (right - left)]

    tracks = None
    if series and series[0]["style"] is not None:
        tracks = track_lines(series[0]["mask"], [sr["style"] for sr in series], x0 + 1, x1 - 1,
                             vertices=points if len(points) == len(xl) else None)
        if tracks is None or not tracks_fit_styles(series[0]["mask"], tracks,
                                                   [sr["style"] for sr in series],
                                                   sorted(points) if len(points) == len(xl) else [x0, x1]):
            return None

    def at(x: int) -> list[float | None]:
        """Value of every series at column x."""
        if series[0]["style"] is None:
            out = []
            for s in series:
                cl = column_clusters(s["mask"], x)
                if not cl:                  # hidden under another line here: bridge a short gap
                    cl = bridge(s["mask"], x)
                out.append(rnd(value(float(np.mean(cl)))) if cl else None)
            return out
        ys: list[float | None] = []
        for tr in tracks:
            win = tr[max(0, x - 5):x + 6]
            if np.all(np.isnan(win)):
                ys.append(None)
                continue
            near = np.flatnonzero(~np.isnan(win))
            ys.append(float(win[near[np.argmin(np.abs(near - min(5, x)))]]))   # nearest tracked column
        runs = _runs(series[0]["mask"][:, max(0, x - 1):x + 2].any(axis=1), max_gap=1)
        for p, q in runs:
            inside = [i for i, y in enumerate(ys) if y is not None and p - 1 <= y <= q + 1]
            if len(inside) >= 2:            # lines drawn over each other here: the run's centre
                for i in inside:
                    ys[i] = (p + q) / 2
        if len(runs) == 1 and any(y is None for y in ys) and min(x - x0, x1 - x) <= 4:
            # a line not tracked to this point, where every line shares one run (a common start)
            p, q = runs[0]
            if all(y is None or p - 1 <= y <= q + 1 for y in ys):
                ys = [(p + q) / 2] * len(ys)
        return [None if y is None else rnd(value(y)) for y in ys]

    notes: list[str] = []
    xs, table_series = [], []
    edges = sorted(set([x0] + vx + [x1]))
    edges = [e for i, e in enumerate(edges) if i == 0 or e - edges[i - 1] > 5]
    intervals = list(zip(edges[:-1], edges[1:]))
    if xl and len(intervals) == len(xl) and len(intervals) > 1:
        # one label per interval between vertical gridlines: high / low / last of each interval
        xs = xl
        for s in series:
            hi_v, lo_v, last_v = [], [], []
            for p, q in intervals:
                cols = [c for c in range(p + 2, q - 1) if s["mask"][:, c].any()]
                ys = np.flatnonzero(s["mask"][:, p + 2:q - 1].any(axis=1))
                if not cols or ys.size == 0:
                    hi_v.append(None), lo_v.append(None), last_v.append(None)
                    continue
                hi_v.append(rnd(value(ys.min() + 0.5)))
                lo_v.append(rnd(value(ys.max() - 0.5)))
                cl = column_clusters(s["mask"], cols[-1], half=0)
                last_v.append(rnd(value(float(np.mean(cl)))) if cl else None)
            table_series += [{"name": f"{s['name']} - highest in period", "values": hi_v},
                             {"name": f"{s['name']} - lowest in period", "values": lo_v},
                             {"name": f"{s['name']} - last value in period", "values": last_v}]
    elif xl and len(points) == len(xl):
        xs = xl
        cols_at = [int(round(min(max(b, x0 + 2), x1 - 2))) for b in points]
        vals = [at(c) for c in cols_at]
        for i, s in enumerate(series):
            table_series.append({"name": s["name"], "values": [v[i] for v in vals]})
    else:
        notes.append("x positions could not be matched to the x-axis labels")

    for s in series:
        if s["style"] is not None:
            continue                       # extremes of a shared-colour mask mix the series
        ys = np.flatnonzero(s["mask"].any(axis=1))
        if ys.size:
            notes.append(f"{s['name']}: highest point on the chart {rnd(value(ys.min() + 0.5))}, "
                         f"lowest point {rnd(value(ys.max() - 0.5))}")
    if not table_series and not notes:
        return None
    return {"title": labels.get("title") or "", "unit": labels.get("unit") or "", "type": "line",
            "x": xs, "series": table_series,
            "_notes": {"other": notes + [f"values measured from pixel positions; one pixel = {abs(cb):.3g} "
                                         "units on the y-axis"]}}


def parse_raster_chart(page: fitz.Page, clip: fitz.Rect, vlm) -> tuple[dict | None, str]:
    """(table or None, raw VLM label reply)."""
    a = chart_image(page, clip)
    resp = vlm.ask(LABEL_PROMPT, images=[to_png(a)])
    labels = parse_labels(resp.text)
    try:
        t = digitize(a, labels)
    except Exception:  # noqa: BLE001  an odd image must never break the pipeline
        t = None
    return t, resp.text
