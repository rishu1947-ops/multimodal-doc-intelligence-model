from pathlib import Path

import fitz
import pytest

from docintel.chart_vector import parse_vector_chart
from docintel.qa_tools import (apply_calculator, merge_headers, normalize_negative, region_rows,
                               safe_eval, structure_table)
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
