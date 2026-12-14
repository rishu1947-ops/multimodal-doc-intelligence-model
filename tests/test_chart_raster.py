"""Raster line-chart digitizer: synthetic charts with known values (no VLM needed: labels given)."""
import io
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from docintel.chart_raster import calibrate, digitize, parse_labels  # noqa: E402


def render(fig) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return np.asarray(Image.open(buf).convert("RGB")).astype(np.int16)


def line_chart(series: dict, styles=None, colours=None, ylim=(0, 400), n_grid=9, vgrid=False):
    n = len(next(iter(series.values())))
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    for i, (name, v) in enumerate(series.items()):
        ax.plot(range(n), v, label=name, lw=2.2 if i == 0 else 1.8,
                color=(colours or ["#1f4e8c", "#c0392b", "#27ae60"])[i],
                linestyle=(styles or ["-", "-", "-"])[i])
    ax.set_ylim(*ylim)
    ax.set_yticks(np.linspace(*ylim, n_grid))
    ax.set_xlim(0, n - 1)
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"Dec-{20 + i}" for i in range(n)])
    ax.grid(axis="y", color="#999999", lw=0.8)
    if vgrid:
        ax.grid(axis="x", color="#000000", lw=0.8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=4)
    ax.tick_params(axis="y", length=0)
    if len(series) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(series), frameon=False)
    fig.tight_layout()
    labels = {"y": list(np.linspace(ylim[1], ylim[0], n_grid)), "x": [f"Dec-{20 + i}" for i in range(n)],
              "legend": list(series) if len(series) > 1 else []}
    return render(fig), labels


def close(got, want, tol):
    return all(g is not None and abs(g - w) <= tol for g, w in zip(got, want))


def test_parse_labels():
    lab = parse_labels("TITLE: <chart title, or none>\nUNIT: $ in millions\nY: $400, $350, $300\n"
                       "X: Dec-20 | Dec-21\nLEGEND: none")
    assert lab["y"] == [400, 350, 300] and lab["x"] == ["Dec-20", "Dec-21"]
    assert lab["title"] == "" and lab["unit"] == "$ in millions" and lab["legend"] == []
    assert parse_labels("Y: 1,000, 500, 0")["y"] == [1000, 500, 0]


def test_calibrate_needs_one_arithmetic_label_per_gridline():
    assert calibrate([10, 20, 30], [100, 50, 0]) is not None
    assert calibrate([10, 20, 30], [0, 50, 100]) is not None        # ascending list is reversed
    assert calibrate([10, 20, 30], [100, 60, 0]) is None             # not arithmetic
    assert calibrate([10, 20, 30, 40], [100, 50, 0]) is None         # a label missing


def test_two_colours():
    want = {"A": [100, 150, 130, 220, 300], "B": [100, 90, 160, 140, 120]}
    a, lab = line_chart(want)
    t = digitize(a, lab)
    assert t is not None and t["x"] == lab["x"]
    for s, name in zip(t["series"], want):
        assert s["name"] == name
        assert close(s["values"], want[name], 0.015 * 400), (s, want[name])


@pytest.mark.parametrize("want", [
    {"Solid": [100, 150, 140, 160, 240, 370], "Dotted": [100, 125, 105, 130, 165, 195],
     "Dashed": [100, 135, 120, 135, 180, 205]},
    {"Solid": [100, 180, 260, 240, 300], "Dotted": [100, 90, 60, 120, 150]},
])
def test_same_colour_dash_styles_refuse_or_are_right(want):
    """Lines of one colour can run together; the digitizer may refuse, but must not mix them up."""
    a, lab = line_chart(want, styles=["-", ":", "--"], colours=["#1f4e8c"] * 3)
    t = digitize(a, lab)
    if t is None:
        return
    for s, name in zip(t["series"], want):
        for g, w in zip(s["values"], want[name]):
            assert g is None or abs(g - w) <= 0.02 * 400, (name, s["values"], want[name])


PDF = Path(__file__).resolve().parents[1] / "annual-report.pdf"


@pytest.mark.skipif(not PDF.exists(), reason="annual report not present")
def test_real_stock_chart_three_dash_styles():
    """Goldman 2025 annual report p.261: an image, three blue lines (solid / dotted / dashed).
    The printed table under it gives the true values."""
    import fitz
    from docintel.chart_raster import chart_image
    page = fitz.open(PDF)[260]
    a = chart_image(page, fitz.Rect(34, 145, 290, 266))
    t = digitize(a, {"y": [400, 350, 300, 250, 200, 150, 100, 50, 0],
                     "x": [f"Dec-{y}" for y in range(20, 26)],
                     "legend": ["GS", "S&P 500", "S&P 500 Financials"]})
    truth = {"GS": [100, 147.59, 135.99, 157.63, 239.64, 375.30],
             "S&P 500": [100, 128.68, 105.36, 133.03, 166.29, 195.99],
             "S&P 500 Financials": [100, 134.87, 120.61, 135.21, 176.45, 202.86]}
    assert t is not None
    for s in t["series"]:
        assert close(s["values"], truth[s["name"]], 0.03 * truth[s["name"]][-1] + 1), s


@pytest.mark.skipif(not PDF.exists(), reason="annual report not present")
def test_real_var_chart_quarters():
    """p.139 daily VaR: the high/low VaR table says $116mn and $69mn for the year."""
    import fitz
    from docintel.chart_raster import chart_image
    page = fitz.open(PDF)[138]
    a = chart_image(page, fitz.Rect(300, 50, 562, 262))
    t = digitize(a, {"y": [150, 120, 90, 60, 30, 0],
                     "x": ["First Quarter 2025", "Second Quarter 2025", "Third Quarter 2025",
                           "Fourth Quarter 2025"]})
    hi = next(s for s in t["series"] if "highest" in s["name"])["values"]
    lo = next(s for s in t["series"] if "lowest" in s["name"])["values"]
    assert abs(max(hi) - 116) <= 2 and abs(min(lo) - 69) <= 2


def test_interval_labels_give_high_low_last():
    rng = np.random.default_rng(0)
    v = 90 + np.cumsum(rng.normal(0, 3, 200))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.plot(np.linspace(0, 4, 200), v, color="black", lw=1)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 30, 60, 90, 120, 150])
    ax.set_xlim(0, 4)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels([])
    ax.set_xticks([0.5, 1.5, 2.5, 3.5], ["Q1", "Q2", "Q3", "Q4"], minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.grid(axis="both", which="major", color="black", lw=0.8)
    fig.tight_layout()
    a = render(fig)
    t = digitize(a, {"y": [150, 120, 90, 60, 30, 0], "x": ["Q1", "Q2", "Q3", "Q4"]})
    assert t is not None and t["x"] == ["Q1", "Q2", "Q3", "Q4"]
    hi = next(s for s in t["series"] if "highest" in s["name"])["values"]
    lo = next(s for s in t["series"] if "lowest" in s["name"])["values"]
    assert abs(max(hi) - v.max()) <= 2 and abs(min(lo) - v.min()) <= 2


def test_bar_chart_is_refused():
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=120)
    ax.bar(range(5), [120, 250, 180, 300, 90], color="#1f4e8c")
    ax.set_ylim(0, 400)
    ax.set_yticks(np.linspace(0, 400, 9))
    ax.set_xticks(range(5), [f"Y{i}" for i in range(5)])
    ax.grid(axis="y", color="#999999")
    ax.set_axisbelow(True)
    fig.tight_layout()
    t = digitize(render(fig), {"y": list(np.linspace(400, 0, 9)), "x": [f"Y{i}" for i in range(5)]})
    assert t is None


@pytest.mark.parametrize("bad", [{"y": []}, {"y": [400, 300, 100]}])
def test_wrong_labels_are_refused(bad):
    a, _ = line_chart({"A": [100, 200, 300]})
    assert digitize(a, bad) is None
