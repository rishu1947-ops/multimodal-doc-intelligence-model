"""The golden questions reworded the way a user would ask them: no source named.

golden.jsonl questions all say where the answer is ("Per the segment operating results table, ...",
"In the 'Financing Net Revenues in FICC and Equities' chart, ..."). The region search uses that
wording (regions.kind_hint, decompose.split_question), and real users won't give it. This set keeps
every id, answer, unit, tolerance and evidence box, and changes only the question, so the two sets
compare directly. Rules for the rewrites:
  - no 'chart', 'graph', 'table', 'statements of ...', 'text', or a quoted chart title
  - the question must still have one answer in the whole report (the four unanswerable items were
    checked against all pages: 2022 EPS, 2022 AWM net revenues, 2026 revenues and 2020 FICC
    financing are printed nowhere)
  - definitions a user would give stay ("efficiency ratio (total operating expenses divided by ...)")
  - some use the abbreviations people use (EPS, ROE, AWM), which BM25 can't match to the full words
Questions that already named no source are kept as they are. Run:
    python data/goldman_2025/build_natural.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SRC, OUT = HERE / "golden.jsonl", HERE / "golden_natural.jsonl"

NATURAL = {
    "gs25-c-firmrev-2019": "What were firmwide net revenues in 2019?",
    "gs25-c-firmrev-apple": "How large was the impact from the Apple Card transition on 2025 net revenues?",
    "gs25-c-firmrev-growth": "By what percentage did net revenues grow from 2019 ($36.55bn) to 2025 ($58.28bn)?",
    "gs25-c-fin-total-2025": "What were total financing net revenues across FICC and Equities in 2025?",
    "gs25-c-fin-ficc-2023": "What were FICC financing net revenues in 2023?",
    "gs25-c-fin-eq-2024": "How much did Equities financing generate in net revenues in 2024?",
    "gs25-c-fin-share-2022": "In 2022, what percentage of FICC and Equities net revenues came from financing?",
    "gs25-c-fin-cagr": "What has been the compound annual growth rate of FICC and Equities financing net revenues?",
    "gs25-c-fin-eq-first5": "In which year did Equities financing net revenues first exceed $5 billion?",
    "gs25-c-fin-ficc-growth": "By what percentage did FICC financing net revenues grow from 2021 to 2025?",
    "gs25-c-awm-total-2021": "What were Asset & Wealth Management's total durable revenues in 2021?",
    "gs25-c-awm-fees-2022": "What were AWM management and other fees in 2022?",
    "gs25-c-awm-pbl-2025": "How much revenue did private banking and lending generate in 2025?",
    "gs25-c-awm-yoy-2025": "What was the year-over-year growth in AWM's total durable revenues from 2024 to 2025?",
    "gs25-c-awm-pbl-max": "Between 2021 and 2025, which year had the highest private banking and lending revenues?",
    "gs25-c-var-peak": "Approximately what was the highest daily VaR during 2025, in $ millions?",
    "gs25-c-var-trough": "Approximately what was the lowest daily VaR during 2025, in $ millions?",
    "gs25-c-stock-gs-2025": "What was $100 invested in Goldman Sachs stock at the end of 2020 worth at December 2025?",
    "gs25-c-stock-spx-2022": "What was $100 invested in the S&P 500 Index at the end of 2020 worth at December 2022?",
    "gs25-c-stock-leader": "Of Goldman Sachs, the S&P 500 Index and the S&P 500 Financials Index, which had the "
                           "highest cumulative total return by the end of 2025?",
    "gs25-t-stock-spxf-2024": "What was $100 invested in the S&P 500 Financials Index worth as of December 2024?",
    "gs25-t-stock-gs-cagr": "What was the compound annual growth rate of a $100 investment in Goldman Sachs from "
                            "December 2020 to December 2025?",
    "gs25-m-fin-share-2025": "What percentage of combined FICC and Equities net revenues in 2025 came from financing?",
    "gs25-m-eq-nonfin-2025": "What were Equities net revenues in 2025 excluding financing?",
    "gs25-u-firmrev-2026": "What were firmwide net revenues in 2026?",
    "gs25-u-fin-2020": "What were FICC financing net revenues in 2020?",
    "gs25-t-is-ib-2025": "What were investment banking revenues in 2025, in $ millions?",
    "gs25-t-is-mm-2024": "How much did market making bring in during 2024, in $ millions?",
    "gs25-t-is-nii-2023": "What was net interest income in 2023, in $ millions?",
    "gs25-t-is-pcl-2025": "What was the firm's provision for credit losses in 2025, in $ millions?",
    "gs25-t-is-comp-2025": "How much did the firm spend on compensation and benefits in 2025, in $ millions?",
    "gs25-t-is-opex-2024": "What were total operating expenses in 2024, in $ millions?",
    "gs25-t-is-eps-2025": "What was diluted EPS in 2025?",
    "gs25-t-is-pref-2023": "How much was paid in preferred stock dividends in 2023, in $ millions?",
    "gs25-t-is-shares-2024": "What was the average diluted share count in 2024, in millions?",
    "gs25-t-is-effratio-2025": "What was the efficiency ratio (total operating expenses divided by total net "
                               "revenues) in 2025, as a percentage?",
    "gs25-t-is-nii-growth": "By what percentage did net interest income grow from 2024 to 2025?",
    "gs25-t-is-taxrate-2025": "What was the effective tax rate (provision for taxes divided by pre-tax earnings) "
                              "in 2025, as a percentage?",
    "gs25-t-is-compratio-2024": "What were compensation and benefits expenses as a percentage of total net "
                                "revenues in 2024?",
    "gs25-t-is-mm-change": "By how much did market making revenues change from 2023 to 2025, in $ millions?",
    "gs25-t-is-ib-share-2025": "What share of total net revenues came from investment banking in 2025, as a "
                               "percentage?",
    "gs25-t-is-ib-im-2025": "What were investment banking and investment management revenues combined in 2025, "
                            "in $ millions?",
    "gs25-t-ov-roe-2025": "What was the firm's ROE in 2025?",
    "gs25-t-ov-rote-2024": "What was return on average tangible common equity in 2024?",
    "gs25-t-ov-payout-2023": "What was the dividend payout ratio in 2023?",
    "gs25-t-ov-roe-change": "By how many percentage points did the firm's ROE change from 2023 to 2025?",
    "gs25-t-nr-opt-2025": "What were other principal transactions revenues in 2025, in $ millions?",
    "gs25-t-seg-gbm-rev-2025": "What were Global Banking & Markets net revenues in 2025, in $ millions?",
    "gs25-t-seg-awm-pretax-2024": "What were Asset & Wealth Management's pre-tax earnings in 2024, in $ millions?",
    "gs25-t-seg-ps-pcl-2025": "What was the provision for credit losses in Platform Solutions in 2025, in $ millions?",
    "gs25-t-seg-gbm-roe-2023": "What return on average common equity did Global Banking & Markets earn in 2023?",
    "gs25-t-seg-ps-roe-2024": "What was Platform Solutions' return on average common equity in 2024?",
    "gs25-t-seg-gbm-share-2025": "What percentage of total firm net revenues came from Global Banking & Markets "
                                 "in 2025?",
    "gs25-t-seg-awm-margin-2025": "What was the AWM pre-tax margin (pre-tax earnings divided by net revenues) in "
                                  "2025, as a percentage?",
    "gs25-t-seg-gbm-growth": "By what percentage did Global Banking & Markets net revenues grow from 2024 to 2025?",
    "gs25-m-fin-of-gbm-2025": "What percentage of Global Banking & Markets 2025 net revenues came from FICC and "
                              "Equities financing?",
    "gs25-m-durable-of-awm-2025": "What percentage of Asset & Wealth Management's 2025 net revenues were durable "
                                  "revenues?",
    "gs25-u-is-eps-2022": "What was diluted earnings per common share in 2022?",
    "gs25-u-seg-awm-2022": "What were Asset & Wealth Management net revenues in 2022?",
}
SOURCE_WORDS = ("chart", "graph", "table", "statements of", "from the text")
QUOTED_TITLE = re.compile(r"(^|\s)'[A-Z]")

items = [json.loads(ln) for ln in open(SRC, encoding="utf-8")]
unknown = set(NATURAL) - {it["id"] for it in items}
assert not unknown, f"ids not in golden.jsonl: {unknown}"
out = []
for it in items:
    q = NATURAL.get(it["id"], it["question"])
    named = [w for w in SOURCE_WORDS if w in q.lower()] + QUOTED_TITLE.findall(q)
    assert not named, f"{it['id']} still names its source: {named}"
    out.append({**it, "question": q, "question_original": it["question"]})

with open(OUT, "w", encoding="utf-8") as f:
    for it in out:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
print(f"wrote {len(out)} items ({sum(it['id'] in NATURAL for it in items)} reworded) -> {OUT}")
