"""Synthetic financial chart factory (report section 5.1).

Renders charts in annual-report / broker house styles with matplotlib. Each chart comes with
the exact table it was drawn from, so it costs nothing to label. Covers bar, stacked bar (segment
labels + totals, CAGR callouts), grouped bar, horizontal bar, multi-line, bar+line dual-axis
combo, pie/donut and waterfall; $bn/$mn/%/bps units; FY/E-suffixed and quarterly periods;
data labels on/off.

Gold values are what a careful reader can recover: the printed label (at printed precision)
when labels are shown, otherwise the true value rounded to 2 dp (scored with a looser tolerance).

    python -m docintel.chartgen --out data/synth_charts --n 6000 --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType in PDFs, so the text layer is extractable
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .derender import to_target_text  # noqa: E402

# ---------------------------------------------------------------- vocab / styles
SEGMENTS = [
    "FICC", "Equities", "Investment banking fees", "Asset management", "Wealth management",
    "Private banking and lending", "Management and other fees", "Platform Solutions",
    "Consumer banking", "Commercial banking", "Card services", "Mortgage", "Trading",
    "Advisory", "Underwriting", "Net interest income", "Non-interest income", "Fee income",
    "Retail", "Institutional", "Americas", "EMEA", "Asia Pacific", "North America", "Europe",
    "Software", "Hardware", "Services", "Subscriptions", "Licensing", "Cloud", "Data center",
    "Gaming", "Automotive", "Payments", "Deposits", "Loans", "Securities", "Insurance",
    "Equity financing", "FICC financing", "Alternatives", "Fixed income", "Liquidity",
    "Compensation", "Technology", "Occupancy", "Marketing", "Professional fees", "Other",
]
METRICS = [
    "Net Revenues", "Net Earnings", "Operating Income", "Revenue", "EBITDA", "Free Cash Flow",
    "Assets Under Supervision", "Total Deposits", "Loans", "Expenses", "Diluted EPS",
    "Return on Equity", "Book Value per Share", "Capital Returned", "Dividends per Share",
    "Durable Revenues", "Operating Margin", "Net Interest Margin", "CET1 Ratio", "Headcount",
]
QUALIFIERS = ["", "Firmwide ", "Total ", "Adjusted ", "Segment ", "Quarterly ", "Annual ",
              "Record ", "Core ", "Reported "]
PALETTES = [
    ["#0b2545", "#7ea8d6", "#a9c4e5", "#13315c", "#8da9c4"],  # navy / light blue
    ["#1f3a5f", "#9bb7d4", "#4f6d8f", "#c9d6e3", "#2e5077"],
    ["#003f5c", "#58508d", "#bc5090", "#ff6361", "#ffa600"],
    ["#1b4332", "#52b788", "#95d5b2", "#2d6a4f", "#b7e4c7"],
    ["#222222", "#777777", "#aaaaaa", "#444444", "#cccccc"],
    ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"],
    ["#00205b", "#c8102e", "#8a8d8f", "#5b7f95", "#e4a024"],
    ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"],
    ["#5c2a9d", "#b28dff", "#2a9d8f", "#e9c46a", "#264653"],
    ["#7f1d1d", "#f87171", "#fca5a5", "#b91c1c", "#fee2e2"],
]
_FONTS = None


def fonts() -> list[str]:
    global _FONTS
    if _FONTS is None:
        have = {f.name for f in font_manager.fontManager.ttflist}
        want = ["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif", "Arial",
                "Helvetica", "Calibri", "Georgia", "Times New Roman", "Verdana", "Tahoma",
                "Segoe UI", "Roboto", "Open Sans", "Lato", "Source Sans Pro", "Noto Sans"]
        _FONTS = [f for f in want if f in have] or ["DejaVu Sans"]
    return _FONTS


# ---------------------------------------------------------------- data sampling
def periods(r: random.Random, n: int) -> list[str]:
    kind = r.choices(["year", "fy", "fy_short", "quarter", "year_est", "month_year"], [5, 2, 2, 2, 2, 1])[0]
    start = r.randint(2010, 2026 - n + 1)
    years = list(range(start, start + n))
    if kind == "year":
        return [str(y) for y in years]
    if kind == "fy":
        return [f"FY{y}" for y in years]
    if kind == "fy_short":
        return [f"FY{y % 100:02d}" for y in years]
    if kind == "month_year":
        mon = r.choice(["Dec", "Mar", "Jun", "Sep", "Jan"])
        return [f"{mon}-{y % 100:02d}" for y in years]
    if kind == "year_est":
        k = r.randint(1, min(3, n - 1))
        suf = r.choice(["E", "F", "e"])
        return [str(y) + (suf if i >= n - k else "") for i, y in enumerate(years)]
    q, y = r.randint(1, 4), r.randint(18, 25)
    pat = r.choice(["{q}Q{y:02d}", "Q{q} {Y}", "{q}Q{Y}", "Q{q}'{y:02d}"])
    out = []
    for _ in range(n):
        out.append(pat.format(q=q, y=y, Y=2000 + y))
        q += 1
        if q == 5:
            q, y = 1, y + 1
    return out


def unit_spec(r: random.Random) -> dict:
    u = r.choices(["$bn", "$mn", "%", "$", "bps", "x", "count"], [6, 5, 3, 2, 1, 1, 1])[0]
    if u == "$bn":
        return {"unit": "$bn", "lo": r.choice([0.5, 1, 2, 5, 10, 20]), "dec": r.choice([2, 2, 1]), "pre": "$", "suf": ""}
    if u == "$mn":
        return {"unit": "$mn", "lo": r.choice([20, 100, 500, 1000, 3000]), "dec": r.choice([0, 0, 1]), "pre": "$", "suf": ""}
    if u == "%":
        return {"unit": "%", "lo": r.choice([2, 5, 10, 30]), "dec": r.choice([0, 1, 1, 2]), "pre": "", "suf": "%"}
    if u == "$":
        return {"unit": "$", "lo": r.choice([1, 5, 20, 100]), "dec": 2, "pre": "$", "suf": ""}
    if u == "bps":
        return {"unit": "bps", "lo": r.choice([5, 20, 100]), "dec": 0, "pre": "", "suf": " bps" if r.random() < .3 else ""}
    if u == "x":
        return {"unit": "x", "lo": r.choice([0.5, 2, 8]), "dec": 1, "pre": "", "suf": "x"}
    return {"unit": "count", "lo": r.choice([50, 1000, 20000]), "dec": 0, "pre": "", "suf": ""}


def series_values(r: random.Random, n: int, lo: float, allow_neg=False) -> list[float]:
    v = lo * r.uniform(1, 4)
    drift = r.uniform(-0.08, 0.2)
    vol = r.uniform(0.02, 0.25)
    out = []
    for _ in range(n):
        out.append(v)
        v = v * (1 + drift + r.gauss(0, vol))
        if not allow_neg:
            v = max(v, lo * 0.15)
    return out


def fmt(v: float, us: dict, thousands=True) -> str:
    d = us["dec"]
    s = f"{abs(v):,.{d}f}" if thousands else f"{abs(v):.{d}f}"
    s = f"{us['pre']}{s}{us['suf']}"
    return f"({s})" if v < 0 and us.get("paren_neg") else (f"-{s}" if v < 0 else s)


def rnd(v: float, d: int) -> float:
    x = round(v, d)
    return int(x) if d == 0 else x


# ---------------------------------------------------------------- figure helpers
def fs(delta: float = 0.0) -> float:
    return max(6.5, plt.rcParams["font.size"] + delta)


def headroom(ax, frac=0.18):
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * frac)


def new_fig(r: random.Random, wide=False):
    w = r.uniform(4.2, 7.5) if wide else r.uniform(3.2, 6.5)
    h = r.uniform(2.6, 4.8)
    plt.rcParams.update({"font.family": r.choice(fonts()), "font.size": r.uniform(7, 11)})
    fig, ax = plt.subplots(figsize=(w, h))
    bg = r.choice(["white"] * 6 + ["#f7f7f2", "#f3f6fa", "#fbfbfb"])
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    return fig, ax


def style_axes(r: random.Random, ax, labels_printed: bool, horizontal=False):
    minimal = labels_printed and r.random() < 0.6  # annual-report style: no value axis at all
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if minimal:
        ax.spines["left" if not horizontal else "bottom"].set_visible(False)
        (ax.set_yticks if not horizontal else ax.set_xticks)([])
    else:
        if r.random() < 0.6:
            ax.grid(axis="x" if horizontal else "y", color="#dddddd", lw=0.6)
            ax.set_axisbelow(True)
        if r.random() < 0.4:
            ax.spines["left" if not horizontal else "bottom"].set_visible(False)
    ax.tick_params(length=0 if r.random() < 0.5 else 3)


def title(r: random.Random, ax, text: str, unit: str):
    show_unit = unit not in ("count",) and r.random() < 0.85
    sub = f"({unit})" if show_unit else ""
    if r.random() < 0.6:
        ax.set_title(text + ("\n" + sub if sub else ""), loc="left", fontsize=fs(1.5),
                     fontweight=r.choice(["bold", "normal"]), color=r.choice(["#111111", "#0b2545", "#333333"]))
    else:
        ax.set_title(f"{text} {sub}".strip(), fontsize=fs(1.5),
                     fontweight=r.choice(["bold", "normal"]))
    return show_unit


def legend(r: random.Random, ax, n_series: int, horizontal_ok=True):
    if n_series < 2:
        return
    loc = r.choice(["upper left", "below", "right", "upper center", "best"])
    kw = dict(frameon=r.random() < 0.3, fontsize=fs(-0.5))
    if loc == "below":
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=1 if r.random() < 0.5 else n_series, **kw)
    elif loc == "right":
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), **kw)
    else:
        ax.legend(loc=loc, ncol=n_series if horizontal_ok and r.random() < 0.4 else 1, **kw)


def cagr(first: float, last: float, n_years: int) -> float | None:
    if first <= 0 or last <= 0 or n_years < 1:
        return None
    return (last / first) ** (1 / n_years) - 1


# ---------------------------------------------------------------- chart makers
def make_chart(r: random.Random) -> tuple[plt.Figure, dict, dict]:
    ctype = r.choices(
        ["bar", "stacked_bar", "grouped_bar", "hbar", "line", "combo", "pie", "waterfall"],
        [4, 5, 3, 2, 4, 2, 2, 2])[0]
    return {"bar": bar, "stacked_bar": stacked, "grouped_bar": grouped, "hbar": hbar,
            "line": line, "combo": combo, "pie": pie, "waterfall": waterfall}[ctype](r)


def _meta(r):
    return (r.choice(QUALIFIERS) + r.choice(METRICS)).strip()


def bar(r):
    n = r.randint(3, 9)
    us = unit_spec(r)
    x = periods(r, n)
    vals = series_values(r, n, us["lo"])
    lp = r.random() < 0.7
    fig, ax = new_fig(r)
    pal = r.choice(PALETTES)
    cols = [pal[0]] * n
    if r.random() < 0.4:  # highlight the latest bar, annual-report style
        cols = [pal[1]] * (n - 1) + [pal[0]]
    ax.bar(x, vals, color=cols, width=r.uniform(0.5, 0.8))
    gold = [rnd(v, us["dec"] if lp else 2) for v in vals]
    if lp:
        for i, v in enumerate(vals):
            ax.annotate(fmt(v, us), (i, v), ha="center", va="bottom", xytext=(0, 2), textcoords="offset points",
                        fontsize=fs(-0.5))
    t = _meta(r)
    show_unit = title(r, ax, t, us["unit"])
    style_axes(r, ax, lp)
    if us["unit"] in ("$bn", "$mn") and r.random() < 0.3 and (c := cagr(vals[0], vals[-1], n - 1)):
        headroom(ax)
        ax.text(0.02, 0.95, f"{c:+.0%} CAGR", transform=ax.transAxes, fontsize=plt.rcParams["font.size"], fontweight="bold")
    tab = {"title": t, "unit": us["unit"] if show_unit else "", "type": "bar", "x": x,
           "series": [{"name": t, "values": gold}]}
    return fig, tab, {"labels_printed": lp}


def _seg_names(r, k):
    return r.sample(SEGMENTS, k)


def stacked(r):
    n = r.randint(3, 7)
    k = r.choices([2, 3, 4], [6, 3, 1])[0]
    us = unit_spec(r)
    if us["unit"] in ("%", "bps", "x"):
        us = {"unit": "$bn", "lo": 1, "dec": 2, "pre": "$", "suf": ""}
    x = periods(r, n)
    names = _seg_names(r, k)
    data = [series_values(r, n, us["lo"]) for _ in range(k)]
    lp = r.random() < 0.75
    d = us["dec"]
    if lp:  # labelled segments: make printed totals consistent with printed segments
        data = [[rnd(v, d) for v in s] for s in data]
    fig, ax = new_fig(r)
    pal = r.choice(PALETTES)
    bottom = [0.0] * n
    w = r.uniform(0.5, 0.75)
    order = list(range(k))
    for si in order:
        ax.bar(x, data[si], bottom=bottom, color=pal[si % len(pal)], width=w, label=names[si],
               edgecolor="white" if r.random() < 0.5 else None, linewidth=0.6)
        if lp:
            for i in range(n):
                light = pal[si % len(pal)].lower() in ("#7ea8d6", "#a9c4e5", "#9bb7d4", "#c9d6e3", "#95d5b2",
                                                       "#b7e4c7", "#aaaaaa", "#cccccc", "#ffa600", "#fca5a5", "#fee2e2", "#b28dff", "#e9c46a", "#8da9c4")
                ax.text(i, bottom[i] + data[si][i] / 2, fmt(data[si][i], us), ha="center", va="center",
                        fontsize=fs(-1.5), color="#111111" if light else "white")
        bottom = [b + v for b, v in zip(bottom, data[si])]
    show_tot = lp and r.random() < 0.8
    if show_tot:
        for i in range(n):
            ax.annotate(fmt(bottom[i], us), (i, bottom[i]), ha="center", va="bottom", xytext=(0, 2),
                        textcoords="offset points", fontweight="bold", fontsize=fs(-0.5))
    t = _meta(r)
    show_unit = title(r, ax, t, us["unit"])
    style_axes(r, ax, lp)
    if r.random() < 0.35 and (c := cagr(bottom[0], bottom[-1], n - 1)):
        headroom(ax)
        ax.text(0.02, 0.95, f"{c:+.0%} CAGR", transform=ax.transAxes, fontweight="bold")
    legend(r, ax, k)
    series = [{"name": names[si], "values": [rnd(v, d if lp else 2) for v in data[si]]} for si in range(k)]
    tab = {"title": t, "unit": us["unit"] if show_unit else "", "type": "stacked_bar", "x": x, "series": series}
    return fig, tab, {"labels_printed": lp}


def grouped(r):
    n = r.randint(2, 6)
    k = r.choice([2, 2, 3])
    us = unit_spec(r)
    x = periods(r, n) if r.random() < 0.6 else r.sample(SEGMENTS, n)
    names = periods(r, k) if r.random() < 0.3 else _seg_names(r, k)
    data = [series_values(r, n, us["lo"]) for _ in range(k)]
    lp = r.random() < 0.6
    fig, ax = new_fig(r, wide=True)
    pal = r.choice(PALETTES)
    w = 0.8 / k
    for si in range(k):
        xs = [i - 0.4 + w * (si + 0.5) for i in range(n)]
        ax.bar(xs, data[si], width=w * 0.95, color=pal[si % len(pal)], label=names[si])
        if lp:
            for xx, v in zip(xs, data[si]):
                ax.annotate(fmt(v, us), (xx, v), ha="center", va="bottom", xytext=(0, 2), textcoords="offset points",
                            fontsize=fs(-2))
    ax.set_xticks(range(n), x)
    if max(len(s) for s in x) > 10:
        ax.tick_params(axis="x", labelrotation=r.choice([0, 20, 30]))
    t = _meta(r)
    show_unit = title(r, ax, t, us["unit"])
    style_axes(r, ax, lp)
    legend(r, ax, k)
    series = [{"name": str(names[si]), "values": [rnd(v, us["dec"] if lp else 2) for v in data[si]]} for si in range(k)]
    return fig, {"title": t, "unit": us["unit"] if show_unit else "", "type": "grouped_bar", "x": x,
                 "series": series}, {"labels_printed": lp}


def hbar(r):
    n = r.randint(3, 8)
    us = unit_spec(r)
    cats = r.sample(SEGMENTS, n)
    vals = [us["lo"] * r.uniform(0.3, 6) for _ in range(n)]
    if r.random() < 0.5:
        cats, vals = zip(*sorted(zip(cats, vals), key=lambda t: t[1]))
        cats, vals = list(cats), list(vals)
    lp = r.random() < 0.8
    fig, ax = new_fig(r)
    pal = r.choice(PALETTES)
    ax.barh(cats, vals, color=pal[0], height=r.uniform(0.5, 0.8))
    if lp:
        for i, v in enumerate(vals):
            ax.annotate(fmt(v, us), (v, i), ha="left", va="center", xytext=(3, 0), textcoords="offset points",
                        fontsize=fs(-1))
    t = _meta(r)
    show_unit = title(r, ax, t, us["unit"])
    style_axes(r, ax, lp, horizontal=True)
    return fig, {"title": t, "unit": us["unit"] if show_unit else "", "type": "hbar", "x": cats,
                 "series": [{"name": t, "values": [rnd(v, us["dec"] if lp else 2) for v in vals]}]}, {"labels_printed": lp}


def line(r):
    n = r.randint(4, 12)
    k = r.choices([1, 2, 3], [3, 4, 3])[0]
    us = unit_spec(r)
    index_chart = r.random() < 0.25  # "value of $100 invested" style
    if index_chart:
        us = {"unit": "$", "lo": 100, "dec": 2, "pre": "$", "suf": ""}
    x = periods(r, n)
    names = _seg_names(r, k) if not index_chart else r.sample(
        ["Company", "S&P 500 Index", "S&P 500 Financials Index", "KBW Bank Index", "Peer median", "MSCI World"], k)
    data = []
    for _ in range(k):
        s = series_values(r, n, us["lo"] * (0.3 if index_chart else 1))
        if index_chart:
            s = [v / s[0] * 100 for v in s]
        data.append(s)
    lp = r.random() < 0.3
    fig, ax = new_fig(r, wide=True)
    pal = r.choice(PALETTES)
    for si in range(k):
        ax.plot(range(n), data[si], color=pal[si % len(pal)], lw=r.uniform(1.2, 2.5), label=names[si],
                marker=r.choice([None, None, "o", "s", "^", "D"]), ms=4,
                ls=r.choice(["-", "-", "-", "--", ":"]) if si else "-")
        if lp:
            for i, v in enumerate(data[si]):
                ax.annotate(fmt(v, us), (i, v), ha="center", va="bottom", xytext=(0, 3), textcoords="offset points",
                            fontsize=fs(-2.5), color=pal[si % len(pal)])
    ax.set_xticks(range(n), x)
    if n > 8:
        ax.tick_params(axis="x", labelrotation=r.choice([0, 45, 90]))
    t = "Comparison of Five-Year Cumulative Total Return" if index_chart and r.random() < .5 else _meta(r)
    show_unit = title(r, ax, t, us["unit"])
    style_axes(r, ax, False)
    if not lp and r.random() < 0.3:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v, {**us, "dec": 0})))
    legend(r, ax, k)
    series = [{"name": names[si], "values": [rnd(v, us["dec"] if lp else 2) for v in data[si]]} for si in range(k)]
    return fig, {"title": t, "unit": us["unit"] if show_unit else "", "type": "line", "x": x,
                 "series": series}, {"labels_printed": lp}


def combo(r):
    n = r.randint(3, 8)
    us = {"unit": r.choice(["$bn", "$mn"]), "lo": r.choice([1, 5, 200]), "dec": r.choice([1, 2]), "pre": "$", "suf": ""}
    ups = {"unit": "%", "lo": 5, "dec": 1, "pre": "", "suf": "%"}
    x = periods(r, n)
    bar_name, line_name = r.choice(METRICS), r.choice(["Margin", "ROE", "Growth (YoY)", "Efficiency ratio", "Payout ratio", "ROTE"])
    bv = series_values(r, n, us["lo"])
    lv = [r.uniform(5, 35)]
    for _ in range(n - 1):
        lv.append(max(0.5, lv[-1] + r.gauss(0, 2.5)))
    lp = r.random() < 0.6
    fig, ax = new_fig(r, wide=True)
    pal = r.choice(PALETTES)
    ax.bar(range(n), bv, color=pal[1], width=0.6, label=f"{bar_name} (LHS)" if r.random() < .5 else bar_name)
    ax2 = ax.twinx()
    ax2.plot(range(n), lv, color=pal[0] if pal[0] != pal[1] else "#c8102e", marker="o", lw=2,
             label=f"{line_name} (RHS)" if r.random() < .5 else line_name)
    ax2.set_ylim(0, max(lv) * r.uniform(1.15, 1.6))
    ax.set_ylim(0, max(bv) * r.uniform(1.15, 1.5))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    if lp:
        for i, v in enumerate(bv):
            ax.text(i, v / 2, fmt(v, us), ha="center", va="center", fontsize=fs(-2))
        for i, v in enumerate(lv):
            ax2.annotate(fmt(v, ups), (i, v), ha="center", va="bottom", xytext=(0, 4), textcoords="offset points",
                         fontsize=fs(-2))
    ax.set_xticks(range(n), x)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    t = f"{bar_name} and {line_name}"
    title(r, ax, t, us["unit"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=fs(-1))
    series = [{"name": l1[0], "values": [rnd(v, us["dec"] if lp else 2) for v in bv]},
              {"name": l2[0], "values": [rnd(v, 1 if lp else 2) for v in lv], "axis": "right"}]
    return fig, {"title": t, "unit": us["unit"], "type": "combo", "x": x, "series": series}, {"labels_printed": lp}


def pie(r):
    k = r.randint(2, 7)
    cats = r.sample(SEGMENTS, k)
    raw = [r.uniform(0.3, 3) for _ in range(k)]
    tot = sum(raw)
    pcts = [round(v / tot * 100) for v in raw]
    pcts[0] += 100 - sum(pcts)  # printed shares sum to 100
    if min(pcts) < 1:
        return pie(r)
    fig, ax = new_fig(r, wide=True)
    pal = r.choice(PALETTES) + r.choice(PALETTES)
    donut = r.random() < 0.5
    wedges, _ = ax.pie(pcts, colors=pal[:k], startangle=r.choice([0, 90, 140]), counterclock=r.random() < .5,
                       wedgeprops={"width": 0.4 if donut else 1, "edgecolor": "white"})
    lab_in_legend = r.random() < 0.5
    for w, c, p in zip(wedges, cats, pcts):
        ang = math.radians((w.theta1 + w.theta2) / 2)
        rad = 1.2 if not lab_in_legend else (0.8 if donut else 0.65)
        txt = f"{p}%" if lab_in_legend else f"{c}\n{p}%"
        ax.text(rad * math.cos(ang), rad * math.sin(ang), txt, ha="center", va="center",
                fontsize=fs(-1.5))
    if lab_in_legend:
        ax.legend(wedges, cats, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    t = r.choice(["Net Revenues by Segment", "Revenue Mix", "Geographic Mix", "Expense Breakdown",
                  "Assets by Region", "Funding Sources", "AUS by Asset Class"]) + (f" {r.randint(2015, 2026)}" if r.random() < .5 else "")
    ax.set_title(t, loc=r.choice(["left", "center"]), fontweight=r.choice(["bold", "normal"]))
    ax.set_aspect("equal")
    return fig, {"title": t, "unit": "%", "type": "pie", "x": cats,
                 "series": [{"name": "share", "values": pcts}]}, {"labels_printed": True}


def waterfall(r):
    us = unit_spec(r)
    if us["unit"] not in ("$bn", "$mn", "$"):
        us = {"unit": "$mn", "lo": 100, "dec": 0, "pre": "$", "suf": ""}
    us = {**us, "paren_neg": r.random() < 0.6}
    k = r.randint(2, 6)
    y0, y1 = r.randint(2018, 2025), None
    y1 = y0 + 1
    d = us["dec"]
    start = rnd(us["lo"] * r.uniform(5, 20), d)
    steps = [rnd(us["lo"] * r.uniform(-3, 4), d) for _ in range(k)]
    end = rnd(start + sum(steps), d)
    cats = [str(y0) if r.random() < .5 else f"FY{y0 % 100:02d}"] + r.sample(SEGMENTS, k) + [
        str(y1) if r.random() < .5 else f"FY{y1 % 100:02d}"]
    vals = [start] + steps + [end]
    fig, ax = new_fig(r, wide=True)
    pal = r.choice(PALETTES)
    up, dn = r.choice([("#2e7d32", "#c62828"), (pal[1], "#999999"), ("#4e79a7", "#e15759")])
    run = start
    ax.bar(0, start, color=pal[0], width=0.6)
    for i, s in enumerate(steps, 1):
        ax.bar(i, abs(s), bottom=min(run, run + s), color=up if s >= 0 else dn, width=0.6)
        run += s
    ax.bar(k + 1, end, color=pal[0], width=0.6)
    for i, v in enumerate(vals):
        # top of bar i: the higher of the running totals before and after step i
        top = vals[0] if i == 0 else (end if i == k + 1 else start + sum(steps[:i - 1]) + max(steps[i - 1], 0))
        ax.annotate(fmt(v, us) if (i in (0, k + 1) or v < 0) else ("+" + fmt(v, us) if r.random() < .5 else fmt(v, us)),
                    (i, top), ha="center", va="bottom", xytext=(0, 2), textcoords="offset points",
                    fontsize=fs(-1.5))
    ax.set_xticks(range(k + 2), cats)
    ax.tick_params(axis="x", labelrotation=r.choice([0, 25, 45]))
    lo = min(start, end, min(start + sum(steps[:i]) for i in range(k + 1)))
    ax.set_ylim(lo * r.uniform(0.0, 0.8) if lo > 0 else lo * 1.2, None)
    t = r.choice(["Net Revenues Bridge", "Expense Walk", "Earnings Bridge", "Capital Walk",
                  "CET1 Capital Bridge", "Operating Income Walk"]) + f" {cats[0]} to {cats[-1]}"
    show_unit = title(r, ax, t, us["unit"])
    style_axes(r, ax, True)
    return fig, {"title": t, "unit": us["unit"] if show_unit else "", "type": "waterfall", "x": cats,
                 "series": [{"name": "value", "values": vals}]}, {"labels_printed": True}


# ---------------------------------------------------------------- driver
def render_one(args: tuple) -> str:
    """fmt="png": matplotlib raster (the original training format).
    fmt="pdf": save a vector PDF (text layer + drawings, like a real filing) and rasterise it with
    PyMuPDF, the same renderer used for real crops. The random stream is identical in both modes."""
    out, seed, i, split = args[:4]
    fmt = args[4] if len(args) > 4 else "png"
    r = random.Random(f"{seed}-{split}-{i}")
    fig, tab, meta = make_chart(r)
    name = f"{split}/{split}_{i:06d}.png"
    dpi, pad = r.choice([90, 100, 110, 130, 150]), r.uniform(0.05, 0.25)
    rec = {"id": f"{split}_{i:06d}", "image": name, "type": tab["type"],
           "labels_printed": meta["labels_printed"], "target": tab, "target_text": to_target_text(tab)}
    if fmt == "pdf":
        import fitz
        pdf_name = name[:-4] + ".pdf"
        fig.savefig(Path(out) / pdf_name, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=pad)
        page = fitz.open(Path(out) / pdf_name)[0]
        page.get_pixmap(dpi=dpi).save(str(Path(out) / name))
        rec.update({"pdf": pdf_name, "page": 1, "bbox": [round(v, 2) for v in page.rect]})
    else:
        fig.savefig(Path(out) / name, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    return json.dumps(rec, ensure_ascii=False)


def generate(out: Path, n: int, seed: int, split: str, workers: int = 1, fmt: str = "png") -> None:
    """Deterministic per (seed, split, index), so results don't depend on the worker count."""
    (out / split).mkdir(parents=True, exist_ok=True)
    path = out / f"{split}.jsonl"
    jobs = [(str(out), seed, i, split, fmt) for i in range(n)]
    with open(path, "w", encoding="utf-8") as f:
        if workers > 1:
            from multiprocessing import Pool
            with Pool(workers) as pool:
                rows = pool.imap(render_one, jobs, chunksize=16)
                for k, row in enumerate(rows, 1):
                    f.write(row + "\n")
                    if k % 500 == 0:
                        print(f"{split}: {k}/{n}", flush=True)
        else:
            for k, job in enumerate(jobs, 1):
                f.write(render_one(job) + "\n")
                if k % 500 == 0:
                    print(f"{split}: {k}/{n}", flush=True)
    print(f"wrote {n} -> {path}")


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synth_charts"))
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--format", choices=["png", "pdf"], default="png")
    a = ap.parse_args()
    if a.n:
        generate(a.out, a.n, a.seed, "train", a.workers, a.format)
    generate(a.out, a.n_val, a.seed + 1000, "val", a.workers, a.format)


if __name__ == "__main__":
    main()
