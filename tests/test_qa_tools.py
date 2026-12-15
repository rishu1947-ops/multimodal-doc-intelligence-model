from pathlib import Path

import fitz
import pytest

from docintel.chart_vector import parse_vector_chart
from docintel.qa_tools import (apply_calculator, build_context, merge_headers, money_unit, normalize_negative,
                               region_rows, safe_eval, scale_chart, structure_table, table_unit, text_facts)
from docintel.scoring import score

PDF = Path(__file__).resolve().parent.parent / "annual-report.pdf"


@pytest.mark.parametrize("expr,val", [("(4.25 / 2.01 - 1) * 100", 111.4428), ("$16.54 - $7.20", 9.34),
                                      ("1,234 + 6", 1240), ("((182.4/100) ** (1/4) - 1)*100", 16.2131),
                                      ("12% * 50", 6), ("round(2/3, 2)", 0.67), ("−5 + 2", -3)])
def test_safe_eval(expr, val):
    assert safe_eval(expr) == pytest.approx(val, abs=1e-3)


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "2 ** 10000", "a + 1"])
def test_safe_eval_rejects(expr):
    with pytest.raises(Exception):
        safe_eval(expr)


def test_calculator_result_is_what_gets_scored():
    item = {"answer": 36.86, "answer_type": "numeric", "unit": "pct", "tolerance": {"type": "rel", "value": 0.01}}
    text, info = apply_calculator("Using 2025 -> CALC: 11.45 / (14.52 + 16.54) * 100\nANSWER: 37")
    assert info["calc_result"] == pytest.approx(36.864, abs=1e-3) and score(text, item).correct
    text, info = apply_calculator("CALC: 1/0\nANSWER: 5")         # bad expression keeps the model's answer
    assert info["calc_error"] and text.endswith("ANSWER: 5")
    text, _ = apply_calculator("CALC: 1+1\nANSWER: CANNOT_DETERMINE")  # abstention wins
    assert text.endswith("CANNOT_DETERMINE")
    for reply, final in [("CALC: 3.35\nANSWER: 2025", "2025"), ("CALC: (68)\nANSWER: -68", "-68"),
                         ("CALC: 16.54 - 7.2; ANSWER: 4.25", "9.34"), ("CALC: round(2/3, 2)\nANSWER: CALC", "0.67")]:
        text, _ = apply_calculator(reply)   # bare numbers are lookups; text after ';' is not part of the expression
        assert text.rstrip().endswith(final), (reply, text)


def test_merge_headers():
    rows = [["2025", "2024"], ["$ in millions", "High", "Low", "High", "Low"], ["Equity prices", "$63", "$36", "$65", "$25"]]
    assert merge_headers(rows)[0] == ["$ in millions", "2025 High", "2025 Low", "2024 High", "2024 Low"]


@pytest.mark.skipif(not PDF.exists(), reason="annual report not present")
def test_real_table_rows_and_chart_notes():
    rows = region_rows(PDF, 261, [34, 270, 292, 320])
    assert ["S&P 500 Financials", "$100.00", "$134.87", "$120.61", "$135.21", "$176.45", "$202.86"] in rows
    t = parse_vector_chart(fitz.open(PDF)[4], [345, 428, 545, 695])
    n = t["_notes"]
    assert n["totals"] == [6.03, 7.2, 7.89, 9.28, 11.45]
    assert n["rows"][0]["values"] == ["27%", "28%", "33%", "35%", "37%"] and "As % of" in n["rows"][0]["label"]
    assert "+17% CAGR" in n["other"]


@pytest.mark.parametrize("cell,out", [("(1,113)", "-1,113"), ("$(997)", "-$997"), ("(17.4) %", "-17.4%"),
                                      ("1,544", "1,544"), ("(LHS)", "(LHS)"), ("$151", "$151")])
def test_normalize_negative(cell, out):
    assert normalize_negative(cell) == out


def test_structure_table_labels_columns_sections_and_signs():
    rows = [["Year Ended December"], ["$ in millions", "2025", "2024"], ["Platform Solutions"],
            ["Net revenues", "$151", "$2,129"], ["Provision for credit losses", "(1,380)", "1,544"],
            ["Total operating expenses", "1,380", "1,582"], ["Pre-tax earnings/(loss)", "$151", "$(997)"],
            ["Operating expenses"], ["Compensation", "10", "9"], ["Total operating expenses", "12", "11"],
            ["Net earnings", "5", "4"]]
    lines = structure_table(rows).splitlines()
    assert "Platform Solutions / Provision for credit losses | 2025: -1,380 | 2024: 1,544" in lines
    assert "Platform Solutions / Pre-tax earnings/(loss) | 2025: $151 | 2024: -$997" in lines  # segment block stays open
    assert "Operating expenses / Total operating expenses | 2025: 12 | 2024: 11" in lines
    assert "Net earnings | 2025: 5 | 2024: 4" in lines                                         # ...this one closes


def test_structure_table_trims_long_tables_to_question_rows():
    rows = [["in millions", "2025", "2024"]] + [[f"Item {i}", str(i), str(i)] for i in range(30)] \
        + [["Provision for taxes", "4,676", "4,121"]]
    out = structure_table(rows, "What was the provision for taxes in 2025?")
    assert out.splitlines()[0] == "Provision for taxes | 2025: 4,676 | 2024: 4,121" and "30 other rows" in out
    assert len(structure_table(rows, "What was zzz?").splitlines()) == 31   # nothing matches: keep all


def test_text_facts_separate_value_from_growth_rate():
    f = text_facts("Net revenues in FICC were $14.52 billion, 9% higher than 2024, primarily reflecting x. "
                   "Other words here.")
    assert f == ["- Net revenues in FICC (2025, the year compared with 2024): $14.52 billion",
                 "- Net revenues in FICC: change vs 2024 = +9% (a growth rate, not the value)"]
    f = text_facts("Net revenues in Equities were $13.43 billion, 16% lower than 2023.", factor=1000)
    assert f[0].endswith("$13,430 million (= $13.43 billion)") and "= -16%" in f[1]
    assert text_facts("Revenues reflected higher activity.") == []


def test_units_and_chart_scaling():
    assert money_unit("$bn") == "bn" and money_unit("in millions, except per share") == "mn"
    assert money_unit("%") is None
    assert table_unit([["Year Ended December"], ["$ in millions", "2025", "2024"]]) == "mn"
    t = {"unit": "$bn", "series": [{"name": "Fees", "values": [1.66, 14.89]}, {"name": "As % of X", "values": [27, 28]}],
         "_notes": {"totals": [9.4, None], "rows": [{"label": "share", "values": ["27%", "28%"]}]}}
    t = scale_chart(t, 1000, "$ millions")
    assert t["series"][0]["values"] == ["1,660", "14,890"] and t["series"][1]["values"] == [27, 28]
    assert t["_notes"]["totals"] == ["9,400", None] and t["_notes"]["rows"][0]["values"] == ["27%", "28%"]


@pytest.mark.skipif(not PDF.exists(), reason="annual report not present")
def test_mixed_units_converted_to_millions():
    import json
    gold = {json.loads(l)["id"]: json.loads(l) for l in open(PDF.parent / "data/goldman_2025/golden.jsonl",
            encoding="utf-8") if l.strip() and not l.startswith("//")}
    item = gold["gs25-m-durable-of-awm-2025"]
    ctx, _ = build_context(item, PDF)
    assert "all dollar amounts below are in $ millions" in ctx and "| 2025 | 3,350 | 11,540 | 14,890 |" in ctx
    ctx, _ = build_context(gold["gs25-m-fin-share-2025"], PDF)   # chart + text, both $bn: no conversion
    assert "$ millions" not in ctx and "| 2025 | 4.25 | 7.2 | 11.45 | 37% |" in ctx


@pytest.mark.parametrize("expr,val", [
    ("points_change(new=15.0, old=7.5)", 7.5), ("points_change(new=15.0%, old=7.5%)", 7.5),
    ("pct_change(new=58.28, old=36.55)", 59.4528), ("pct_change(8.62, 5.17)", 66.7311),
    ("change(new=18,390, old=18,635)", -245), ("share(part=14890, total=16679)", 89.2739),
    ("share(part=2.5, total=total(12.0, 8.4))", 12.2549), ("margin(earnings=4,127, revenue=16,679)", 24.7437),
    ("ratio(a=3.35, b=2.88)", 1.1632), ("cagr(start=100, end=375.3, years=5)", 30.2794),
    ("difference(16.54, 7.20)", 9.34), ("total($9,348, $2,223)", 11571)])
def test_safe_eval_formulas(expr, val):
    assert safe_eval(expr) == pytest.approx(val, abs=1e-3)


@pytest.mark.parametrize("expr", ["share(part=1, whole=2)",          # unknown argument name
                                  "share(1)",                         # missing argument
                                  "cagr(start=0, end=5, years=2)",    # undefined growth
                                  "share(**{'part': 1, 'total': 2})", "open(file=1)", "points(new=1, old=2)"])
def test_safe_eval_formulas_reject(expr):
    with pytest.raises(Exception):
        safe_eval(expr)


def test_calculator_uses_a_formula():
    text, info = apply_calculator("ROE row -> CALC: points_change(new=15.0%, old=7.5%)\nANSWER: CALC")
    assert info["calc_result"] == pytest.approx(7.5) and text.endswith("ANSWER: 7.5")
