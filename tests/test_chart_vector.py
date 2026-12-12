import json
from pathlib import Path

import fitz
import pytest

from docintel.chart_vector import parse_num, parse_vector_chart
from docintel.chartgen import render_one
from docintel.derender import score_table

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "annual-report.pdf"


@pytest.mark.parametrize("text,val", [("$11.45", 11.45), ("~$2.26", 2.26), ("(68)", -68.0), ("1,234", 1234.0),
                                      ("12%", 12.0), ("−10", -10.0), ("3.5x", 3.5), ("FY24", None),
                                      ("Dec-20", None), ("+17% CAGR", None)])
def test_parse_num(text, val):
    assert parse_num(text) == val


@pytest.mark.skipif(not PDF.exists(), reason="annual report not present")
@pytest.mark.parametrize("rid,page,bbox", [("gs25-firmwide-rev", 5, [345, 100, 545, 335]),
                                           ("gs25-financing-rev", 5, [345, 428, 545, 695]),
                                           ("gs25-awm-durable", 7, [308, 474, 545, 715])])
def test_real_vector_charts_exact(rid, page, bbox):
    gold = next(json.loads(l) for l in open(ROOT / "data/charts_real/real.jsonl") if rid in l)["target"]
    t = parse_vector_chart(fitz.open(PDF)[page - 1], bbox)
    assert t is not None and score_table(t, gold)["f1"] == 1.0


def test_synthetic_supported_types_mostly_exact(tmp_path):
    """Every synthetic type rendered to PDF (bars, lines, combos, pies, waterfalls): the parser
    should recover nearly all of them."""
    (tmp_path / "val").mkdir()
    n_ok = n = 0
    for i in range(40):
        r = json.loads(render_one((str(tmp_path), 7, i, "val", "pdf")))
        t = parse_vector_chart(fitz.open(tmp_path / r["pdf"])[0], r["bbox"])
        n += 1
        n_ok += score_table(t, r["target"], 0.01 if r["labels_printed"] else 0.05)["f1"] >= 0.99
    assert n == 40 and n_ok / n >= 0.85


def test_raster_region_returns_none():
    if not PDF.exists():
        pytest.skip("annual report not present")
    assert parse_vector_chart(fitz.open(PDF)[260], [34, 153, 290, 266]) is None


@pytest.mark.parametrize("ctype", ["pie", "waterfall"])
def test_synthetic_pies_and_waterfalls_exact(tmp_path, ctype):
    (tmp_path / "val").mkdir()
    n_ok = n = 0
    for i in range(120):
        r = json.loads(render_one((str(tmp_path), 11, i, "val", "pdf")))
        if r["type"] != ctype:
            continue
        t = parse_vector_chart(fitz.open(tmp_path / r["pdf"])[0], r["bbox"])
        n += 1
        n_ok += t is not None and t["type"] == ctype and score_table(t, r["target"])["f1"] >= 0.99
    assert n >= 5 and n_ok / n >= 0.9
