"""Check the golden set against the PDF's text layer (repeatable part of item verification).

  printed_label / table / text : the gold value must be printed inside an evidence region
  derived                      : every number in `inputs` must be printed in the evidence (the
                                 arithmetic itself is in build_golden.py)
  estimate                     : the gold comes from a table; `check_page` must print it
  unanswerable                 : the asked period must NOT appear in the evidence

This catches transcription errors; it does not replace a human reading the question
(verified=true is still a human sign-off). Run:
    python data/goldman_2025/check_golden.py
"""
import json
import re
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docintel.chart_vector import parse_vector_chart  # noqa: E402
from docintel.qa_tools import merge_headers, region_rows  # noqa: E402
PAD = 6


def region_text(doc, ev) -> str:
    p = doc[ev["page"] - 1]
    return " ".join(p.get_text("text", clip=fitz.Rect(ev["bbox"]) + (-PAD, -PAD, PAD, PAD)).split())


def printed_forms(v) -> set[str]:
    """Ways a number can be printed: 2.26 -> 2.26, -68 -> (68), 7.2 -> 7.20, 1234 -> 1,234."""
    v = float(v)
    out = set()
    for d in range(0, 3):
        s = f"{abs(v):,.{d}f}"
        if float(s.replace(",", "")) == abs(v):
            out.add(f"({s})" if v < 0 else s)
    return out


def found(v, text: str) -> bool:
    nums = set(re.findall(r"\(?\d[\d,]*(?:\.\d+)?\)?", text))
    return bool(printed_forms(v) & nums) or any(f.strip("()") in nums for f in printed_forms(v) if v >= 0)


# derived items: the printed inputs their arithmetic uses (see build_golden.py)
DERIVED_INPUTS = {
    "gs25-c-firmrev-growth": [36.55, 58.28],
    "gs25-c-fin-ficc-growth": [2.01, 4.25],
    "gs25-c-awm-yoy-2025": [14.89, 13.30],
    "gs25-t-stock-gs-cagr": [375.30, 100.00],
    "gs25-t-var-end-ccy": [17, 38],
    "gs25-m-fin-share-2025": [11.45, 14.52, 16.54],
    "gs25-m-eq-nonfin-2025": [16.54, 7.20],
    "gs25-t-is-effratio-2025": [37544, 58283],
    "gs25-t-is-nii-growth": [13559, 8056],
    "gs25-t-is-taxrate-2025": [4676, 21852],
    "gs25-t-is-compratio-2024": [16706, 53512],
    "gs25-t-is-mm-change": [17993, 18238],
    "gs25-t-is-ib-share-2025": [9348, 58283],
    "gs25-t-is-ib-im-2025": [9348, 11749],
    "gs25-t-ov-roe-change": [15.0, 7.5],
    "gs25-t-seg-gbm-share-2025": [41453, 58283],
    "gs25-t-seg-awm-margin-2025": [4127, 16679],
    "gs25-t-seg-gbm-growth": [41453, 35067],
    "gs25-m-fin-of-gbm-2025": [11.45, 41453],
    "gs25-m-durable-of-awm-2025": [14.89, 16679],
}
# estimate items: where the gold value is printed (table on the same page)
ESTIMATE_SOURCE = {
    "gs25-c-var-peak": {"page": 139, "bbox": [34, 528, 290, 700]},
    "gs25-c-var-trough": {"page": 139, "bbox": [34, 528, 290, 700]},
    "gs25-c-stock-gs-2025": {"page": 261, "bbox": [34, 270, 292, 320]},
    "gs25-c-stock-spx-2022": {"page": 261, "bbox": [34, 270, 292, 320]},
}


# printed chart/table items: the exact cell (series or row, column) the answer comes from, so a value
# printed elsewhere in the same region (wrong year, wrong series) is caught
CHART_CELL = {   # series name ('Total' = printed stack total; a row label from the chart notes)
    "gs25-c-firmrev-2019": ("Firmwide Net Revenues", "2019"),
    "gs25-c-firmrev-apple": ("Impact from Apple Card transition", "2025"),
    "gs25-c-fin-total-2025": ("Total", "2025"),
    "gs25-c-fin-ficc-2023": ("FICC financing", "2023"),
    "gs25-c-fin-eq-2024": ("Equities financing", "2024"),
    "gs25-c-fin-share-2022": ("As % of FICC and Equities Net Revenues", "2022"),
    "gs25-c-awm-total-2021": ("Total", "2021"),
    "gs25-c-awm-fees-2022": ("Management and other fees", "2022"),
    "gs25-c-awm-pbl-2025": ("Private banking and lending", "2025"),
}
TABLE_CELL = {   # (row label, column header)
    "gs25-t-stock-spxf-2024": ("S&P 500 Financials", "2024"),
    "gs25-t-var-ir-2025": ("Interest rates", "2025"),
    "gs25-t-var-div-2025": ("Diversification effect", "2025"),
    "gs25-t-var-hi-eq": ("Equity prices", "2025 High"),
    "gs25-t-is-ib-2025": ("Investment banking", "2025"),
    "gs25-t-is-mm-2024": ("Market making", "2024"),
    "gs25-t-is-nii-2023": ("Net interest income", "2023"),
    "gs25-t-is-pcl-2025": ("Provision for credit losses", "2025"),
    "gs25-t-is-comp-2025": ("Compensation and benefits", "2025"),
    "gs25-t-is-opex-2024": ("Total operating expenses", "2024"),
    "gs25-t-is-eps-2025": ("Diluted", "2025", "Earnings per common share"),
    "gs25-t-is-pref-2023": ("Preferred stock dividends", "2023"),
    "gs25-t-is-shares-2024": ("Diluted", "2024", "Average common shares"),
    "gs25-t-ov-roe-2025": ("ROE", "2025"),
    "gs25-t-ov-rote-2024": ("ROTE", "2024"),
    "gs25-t-ov-payout-2023": ("Dividend payout ratio", "2023"),
    "gs25-t-nr-opt-2025": ("Other principal transactions", "2025"),
    "gs25-t-seg-gbm-rev-2025": ("Net revenues", "2025", "Global Banking & Markets"),
    "gs25-t-seg-awm-pretax-2024": ("Pre-tax earnings", "2024", "Asset & Wealth Management"),
    "gs25-t-seg-ps-pcl-2025": ("Provision for credit losses", "2025", "Platform Solutions"),
    "gs25-t-seg-gbm-roe-2023": ("Return on average common equity", "2023", "Global Banking & Markets"),
    "gs25-t-seg-ps-roe-2024": ("Return on average common equity", "2024", "Platform Solutions"),
}


def _num(x) -> float | None:
    if x is None:
        return None
    t = str(x).replace("$", "").replace(",", "").replace("%", "").replace(" ", "").strip()
    neg = t.startswith("(") and t.endswith(")")
    try:
        return -float(t.strip("()")) if neg else float(t)
    except ValueError:
        return None


def chart_cell(doc, ev, series: str, cat: str):
    t = parse_vector_chart(doc[ev["page"] - 1], ev["bbox"])
    if t is None or cat not in t["x"]:
        return None
    i = t["x"].index(cat)
    notes = t.get("_notes") or {}
    if series == "Total":
        return (notes.get("totals") or [None] * len(t["x"]))[i]
    for s in t["series"]:
        if s["name"] == series:
            return s["values"][i]
    for r in notes.get("rows", []):
        if r["label"] == series:
            return _num(r["values"][i])
    return None


def table_cell(doc, ev, row: str, col: str, section: str | None = None):
    rows = merge_headers(region_rows(ROOT / "annual-report.pdf", ev["page"], ev["bbox"]))
    header = next((r for r in rows if col in r), None)
    start = next((i for i, r in enumerate(rows) if r and r[0] == section), None) if section else 0
    if start is None:
        return None
    line = next((r for r in rows[start:] if r and r[0] == row), None)
    if header is None or line is None:
        return None
    j = header.index(col) + (len(line) - len(header))   # rows may have a label cell the header lacks
    return _num(line[j]) if 0 <= j < len(line) else None


def check(item: dict, doc) -> str | None:
    err = _check_region(item, doc)
    if err:
        return err
    iid, ev = item["id"], item["evidence"][0]
    if iid in CHART_CELL:
        v = chart_cell(doc, ev, *CHART_CELL[iid])
        return None if v is not None and abs(v - float(item["answer"])) < 1e-6 else f"cell {CHART_CELL[iid]} = {v}"
    if iid in TABLE_CELL:
        v = table_cell(doc, ev, *TABLE_CELL[iid])
        return None if v is not None and abs(v - float(item["answer"])) < 1e-6 else f"cell {TABLE_CELL[iid]} = {v}"
    return None


def _check_region(item: dict, doc) -> str | None:
    """None if fine, else a description of the problem."""
    text = " ".join(region_text(doc, e) for e in item["evidence"])
    src, ans = item["source"], item["answer"]
    if src == "unanswerable":
        years = re.findall(r"\b(?:19|20)\d\d\b", item["question"])
        return f"asked year {years} is printed" if any(y in text for y in years) else None
    if item["answer_type"] == "text":
        if item["id"] == "gs25-c-stock-leader":   # ranking from the table
            t = region_text(doc, ESTIMATE_SOURCE["gs25-c-stock-gs-2025"])
            return None if "375.30" in t and "195.99" in t and "202.86" in t else "table values missing"
        return None if str(ans) in text else f"'{ans}' not printed"
    if src in ("printed_label", "table", "text"):
        return None if found(ans, text) else f"{ans} not printed in evidence"
    if src == "derived":
        miss = [v for v in DERIVED_INPUTS.get(item["id"], []) if not found(v, text)]
        if item["id"] not in DERIVED_INPUTS:
            return "derived item has no recorded inputs"
        return f"inputs {miss} not printed" if miss else None
    if src == "estimate":
        t = region_text(doc, ESTIMATE_SOURCE[item["id"]]) if item["id"] in ESTIMATE_SOURCE else ""
        return None if found(ans, t) else f"{ans} not in its source table"
    return f"unknown source {src}"


def main() -> int:
    items = [json.loads(l) for l in open(Path(__file__).with_name("golden.jsonl"), encoding="utf-8")]
    doc = fitz.open(ROOT / items[0]["doc"])
    bad = 0
    for it in items:
        err = check(it, doc)
        bad += err is not None
        print(f"{'OK ' if err is None else 'BAD'} {it['id']:<24} {it['source']:<13} {err or ''}")
    print(f"\n{len(items) - bad}/{len(items)} items consistent with the PDF")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
