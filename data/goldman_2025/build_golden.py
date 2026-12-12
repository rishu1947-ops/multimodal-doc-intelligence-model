"""Build the seed golden set for the Goldman Sachs 2025 Annual Report.

Every gold value is either printed in the PDF (native text layer, checked by hand) or
derived from printed values by the arithmetic shown here, so it can be audited.
All items start as verified=False until a human signs them off (report section 6).

bbox = [x0, y0, x1, y1] in PDF points (page is 594 x 774). Run:
    python data/goldman_2025/build_golden.py
"""
import json
from pathlib import Path

DOC = "annual-report.pdf"
OUT = Path(__file__).with_name("golden.jsonl")

# ---- evidence regions -------------------------------------------------------
FIRMWIDE_REV = {"page": 5, "bbox": [345, 100, 545, 335], "kind": "chart"}      # vector bar, labels
FINANCING = {"page": 5, "bbox": [345, 428, 545, 695], "kind": "chart"}         # stacked bar, labels
AWM_DURABLE = {"page": 7, "bbox": [308, 474, 545, 715], "kind": "chart"}       # stacked bar, labels
DAILY_VAR = {"page": 139, "bbox": [300, 50, 562, 262], "kind": "chart"}        # raster line, no labels
STOCK_PERF = {"page": 261, "bbox": [34, 145, 290, 266], "kind": "chart"}       # raster line, no labels
STOCK_TABLE = {"page": 261, "bbox": [34, 270, 292, 320], "kind": "table"}
AVG_VAR_TBL = {"page": 139, "bbox": [34, 55, 290, 162], "kind": "table"}
END_VAR_TBL = {"page": 139, "bbox": [34, 247, 290, 352], "kind": "table"}
HILO_VAR_TBL = {"page": 139, "bbox": [34, 528, 290, 700], "kind": "table"}
FICC_TXT_25 = {"page": 100, "bbox": [34, 450, 290, 556], "kind": "text"}
EQ_TXT_25 = {"page": 100, "bbox": [307, 55, 563, 125], "kind": "text"}
EQ_TXT_24 = {"page": 101, "bbox": [34, 55, 290, 101], "kind": "text"}
# batch 2 (12 Dec 2026): financial statements and MD&A tables (10-K section)
INC_STMT = {"page": 160, "bbox": [34, 55, 562, 470], "kind": "table"}       # Consolidated Statements of Earnings
OVERVIEW = {"page": 91, "bbox": [34, 270, 290, 405], "kind": "table"}       # Financial Overview
NETREV_LINE = {"page": 91, "bbox": [307, 330, 562, 452], "kind": "table"}   # net revenues by line item
SEGMENT = {"page": 96, "bbox": [300, 90, 562, 528], "kind": "table"}        # segment operating results

# ---- printed values used for derived answers --------------------------------
# income statement / segments ($ in millions), 2025, 2024, 2023
inc = {"netrev": (58283, 53512, 46254), "opex": (37544, 33767, 34487), "nii": (13559, 8056, 6351),
       "pretax": (21852, 18397, 10739), "tax": (4676, 4121, 2223), "comp": (18906, 16706, 15499),
       "mm": (17993, 18390, 18238), "ib": (9348, 7738, 6218), "im": (11749, 10596, 9532)}
gbm_rev = (41453, 35067, 29994)
awm_rev, awm_pretax = (16679, 16316, 14202), (4127, 4865, 1763)
fin = {2021: (2.01, 4.02), 2022: (2.87, 4.33), 2023: (2.83, 5.06), 2024: (3.78, 5.50), 2025: (4.25, 7.20)}  # (FICC, Equities)
awm = {2021: (1.66, 7.74), 2022: (2.46, 8.77), 2023: (2.58, 9.48), 2024: (2.88, 10.42), 2025: (3.35, 11.54)}  # (PB&L, Mgmt fees)
gs_idx = {2020: 100.00, 2021: 147.59, 2022: 135.99, 2023: 157.63, 2024: 239.64, 2025: 375.30}
spx_idx = {2020: 100.00, 2021: 128.68, 2022: 105.36, 2023: 133.03, 2024: 166.29, 2025: 195.99}
spxf_idx = {2020: 100.00, 2021: 134.87, 2022: 120.61, 2023: 135.21, 2024: 176.45, 2025: 202.86}

EXACT = {"type": "exact"}
REL1 = {"type": "rel", "value": 0.01}     # derived arithmetic on printed values (rounding slack)
EST5 = {"type": "rel", "value": 0.05}     # visual estimate from an unlabelled chart (report: +/-5%)


def q(id, question, answer, unit, modality, source, evidence, tolerance=EXACT,
      answer_type="numeric", aliases=None, notes=""):
    return {
        "id": id, "doc": DOC, "question": question, "answer": answer,
        "answer_type": answer_type, "aliases": aliases or [], "unit": unit,
        "tolerance": tolerance if answer_type == "numeric" else None,
        "modality": modality, "source": source,
        "evidence": evidence if isinstance(evidence, list) else [evidence],
        "verified": False, "notes": notes,
    }


def pct(a, b):  # growth of a over b, in %
    return round((a / b - 1) * 100, 2)


items = [
    # ---- p5 Firmwide Net Revenues (labelled bars) ------------------------------
    q("gs25-c-firmrev-2019", "According to the 'Firmwide Net Revenues' chart, what were firmwide net revenues in 2019?",
      36.55, "usd_bn", "chart", "printed_label", FIRMWIDE_REV),
    q("gs25-c-firmrev-apple", "In the 'Firmwide Net Revenues' chart, what is the approximate value of the 2025 'Impact from Apple Card transition' segment?",
      2.26, "usd_bn", "chart", "printed_label", FIRMWIDE_REV, notes="Printed as '~$2.26'."),
    q("gs25-c-firmrev-growth", "Using the 'Firmwide Net Revenues' chart, by what percentage did net revenues grow from 2019 ($36.55bn) to the 2025 bar value of $58.28bn?",
      pct(58.28, 36.55), "pct", "chart", "derived", FIRMWIDE_REV, REL1),

    # ---- p5 Financing Net Revenues in FICC and Equities (stacked, legend) -------
    q("gs25-c-fin-total-2025", "In the 'Financing Net Revenues in FICC and Equities' chart, what were total financing net revenues in 2025?",
      11.45, "usd_bn", "chart", "printed_label", FINANCING),
    q("gs25-c-fin-ficc-2023", "In the 'Financing Net Revenues in FICC and Equities' chart, what were FICC financing net revenues in 2023?",
      fin[2023][0], "usd_bn", "chart", "printed_label", FINANCING, notes="Legend grounding: FICC = dark top segment."),
    q("gs25-c-fin-eq-2024", "In the 'Financing Net Revenues in FICC and Equities' chart, what were Equities financing net revenues in 2024?",
      fin[2024][1], "usd_bn", "chart", "printed_label", FINANCING, notes="Legend grounding: Equities = light bottom segment."),
    q("gs25-c-fin-share-2022", "In the 'Financing Net Revenues in FICC and Equities' chart, what were financing net revenues as a percentage of FICC and Equities net revenues in 2022?",
      28, "pct", "chart", "printed_label", FINANCING),
    q("gs25-c-fin-cagr", "What compound annual growth rate is annotated on the 'Financing Net Revenues in FICC and Equities' chart?",
      17, "pct", "chart", "printed_label", FINANCING),
    q("gs25-c-fin-eq-first5", "According to the 'Financing Net Revenues in FICC and Equities' chart, in which year did Equities financing net revenues first exceed $5 billion?",
      "2023", "chart", "chart", "printed_label", FINANCING, answer_type="text"),
    q("gs25-c-fin-ficc-growth", "Using the 'Financing Net Revenues in FICC and Equities' chart, by what percentage did FICC financing net revenues grow from 2021 to 2025?",
      pct(fin[2025][0], fin[2021][0]), "pct", "chart", "derived", FINANCING, REL1),

    # ---- p7 More Durable Revenues Across AWM (stacked, legend) ------------------
    q("gs25-c-awm-total-2021", "In the 'More Durable Revenues Across AWM' chart, what were total durable revenues in 2021?",
      9.40, "usd_bn", "chart", "printed_label", AWM_DURABLE),
    q("gs25-c-awm-fees-2022", "In the 'More Durable Revenues Across AWM' chart, what were Management and other fees in 2022?",
      awm[2022][1], "usd_bn", "chart", "printed_label", AWM_DURABLE),
    q("gs25-c-awm-pbl-2025", "In the 'More Durable Revenues Across AWM' chart, what were Private banking and lending revenues in 2025?",
      awm[2025][0], "usd_bn", "chart", "printed_label", AWM_DURABLE),
    q("gs25-c-awm-yoy-2025", "Using the 'More Durable Revenues Across AWM' chart, what was the year-over-year growth in total durable revenues from 2024 to 2025?",
      pct(sum(awm[2025]), sum(awm[2024])), "pct", "chart", "derived", AWM_DURABLE, REL1),
    q("gs25-c-awm-pbl-max", "In the 'More Durable Revenues Across AWM' chart, which year had the highest Private banking and lending revenues?",
      "2025", "chart", "chart", "printed_label", AWM_DURABLE, answer_type="text"),

    # ---- p139 daily VaR line chart (unlabelled raster) --------------------------
    q("gs25-c-var-peak", "Based on the chart of daily VaR for 2025, approximately what was the highest daily VaR during the year, in $ millions?",
      116, "usd_mn", "chart", "estimate", DAILY_VAR, EST5,
      notes="Gold from the high/low VaR table on the same page (Firmwide VaR high $116mn)."),
    q("gs25-c-var-trough", "Based on the chart of daily VaR for 2025, approximately what was the lowest daily VaR during the year, in $ millions?",
      69, "usd_mn", "chart", "estimate", DAILY_VAR, EST5,
      notes="Gold from the high/low VaR table on the same page (Firmwide VaR low $69mn)."),

    # ---- p261 stock performance line chart (unlabelled raster; table is ground truth)
    q("gs25-c-stock-gs-2025", "In the common stock performance graph, approximately what was the value of the $100 investment in The Goldman Sachs Group, Inc. at December 2025?",
      gs_idx[2025], "index", "chart", "estimate", STOCK_PERF, EST5),
    q("gs25-c-stock-spx-2022", "In the common stock performance graph, approximately what was the value of the $100 investment in the S&P 500 Index at December 2022?",
      spx_idx[2022], "index", "chart", "estimate", STOCK_PERF, EST5),
    q("gs25-c-stock-leader", "In the common stock performance graph, which of the three series ended 2025 with the highest value?",
      "Goldman Sachs", "chart", "chart", "estimate", STOCK_PERF, answer_type="text",
      aliases=["Goldman Sachs Group", "Group Inc", "The Goldman Sachs Group, Inc."]),

    # ---- tables -----------------------------------------------------------------
    q("gs25-t-stock-spxf-2024", "Per the stock performance table, what was the value of $100 invested in the S&P 500 Financials as of December 2024?",
      spxf_idx[2024], "index", "table", "table", STOCK_TABLE),
    q("gs25-t-stock-gs-cagr", "Per the stock performance table, what was the compound annual growth rate of the Goldman Sachs investment from December 2020 to December 2025?",
      round(((gs_idx[2025] / 100) ** (1 / 5) - 1) * 100, 2), "pct", "table", "derived", STOCK_TABLE, REL1),
    q("gs25-t-var-ir-2025", "What was the average daily VaR for interest rates in 2025?",
      70, "usd_mn", "table", "table", AVG_VAR_TBL),
    q("gs25-t-var-div-2025", "What was the diversification effect in average daily VaR for 2025?",
      -68, "usd_mn", "table", "table", AVG_VAR_TBL, notes="Printed as (68)."),
    q("gs25-t-var-end-ccy", "By how much did period-end VaR for currency rates change from December 2024 to December 2025?",
      17 - 38, "usd_mn", "table", "derived", END_VAR_TBL),
    q("gs25-t-var-hi-eq", "What was the high VaR for equity prices in 2025?",
      63, "usd_mn", "table", "table", HILO_VAR_TBL),

    # ---- text -------------------------------------------------------------------
    q("gs25-x-ficc-2025", "What were net revenues in FICC for 2025?",
      14.52, "usd_bn", "text", "text", FICC_TXT_25),
    q("gs25-x-eq-2024", "What were net revenues in Equities for 2024?",
      13.43, "usd_bn", "text", "text", EQ_TXT_24),

    # ---- cross-modal (chart + text, two pages) ----------------------------------
    q("gs25-m-fin-share-2025", "Using FICC and Equities net revenues for 2025 from the text and total financing net revenues for 2025 from the financing chart, what percentage of combined FICC and Equities net revenues came from financing?",
      round(11.45 / (14.52 + 16.54) * 100, 2), "pct", "cross", "derived",
      [FINANCING, FICC_TXT_25, EQ_TXT_25], REL1,
      notes="11.45 / (14.52 + 16.54) = 36.86%; chart prints 37% (consistency check)."),
    q("gs25-m-eq-nonfin-2025", "Using Equities net revenues for 2025 from the text and Equities financing net revenues for 2025 from the financing chart, what were Equities net revenues excluding financing?",
      round(16.54 - fin[2025][1], 2), "usd_bn", "cross", "derived", [FINANCING, EQ_TXT_25]),

    # ---- unanswerable (abstention) ----------------------------------------------
    q("gs25-u-firmrev-2026", "According to the 'Firmwide Net Revenues' chart, what were firmwide net revenues in 2026?",
      "CANNOT_DETERMINE", "", "chart", "unanswerable", FIRMWIDE_REV, answer_type="unanswerable"),
    q("gs25-u-fin-2020", "In the 'Financing Net Revenues in FICC and Equities' chart, what were FICC financing net revenues in 2020?",
      "CANNOT_DETERMINE", "", "chart", "unanswerable", FINANCING, answer_type="unanswerable"),

    # ==== batch 2: financial statement tables ====================================
    # ---- p160 Consolidated Statements of Earnings ------------------------------
    q("gs25-t-is-ib-2025", "Per the consolidated statements of earnings, what were investment banking revenues in 2025, in $ millions?",
      9348, "usd_mn", "table", "table", INC_STMT),
    q("gs25-t-is-mm-2024", "Per the consolidated statements of earnings, what were market making revenues in 2024, in $ millions?",
      18390, "usd_mn", "table", "table", INC_STMT),
    q("gs25-t-is-nii-2023", "Per the consolidated statements of earnings, what was net interest income in 2023, in $ millions?",
      6351, "usd_mn", "table", "table", INC_STMT),
    q("gs25-t-is-pcl-2025", "Per the consolidated statements of earnings, what was the provision for credit losses in 2025, in $ millions?",
      -1113, "usd_mn", "table", "table", INC_STMT, notes="Printed as (1,113): a release, i.e. negative."),
    q("gs25-t-is-comp-2025", "Per the consolidated statements of earnings, what were compensation and benefits expenses in 2025, in $ millions?",
      18906, "usd_mn", "table", "table", INC_STMT),
    q("gs25-t-is-opex-2024", "Per the consolidated statements of earnings, what were total operating expenses in 2024, in $ millions?",
      33767, "usd_mn", "table", "table", INC_STMT),
    q("gs25-t-is-eps-2025", "Per the consolidated statements of earnings, what was diluted earnings per common share in 2025?",
      51.32, "usd", "table", "table", INC_STMT),
    q("gs25-t-is-pref-2023", "Per the consolidated statements of earnings, what were preferred stock dividends in 2023, in $ millions?",
      609, "usd_mn", "table", "table", INC_STMT),
    q("gs25-t-is-shares-2024", "Per the consolidated statements of earnings, what was the average number of diluted common shares in 2024, in millions?",
      333.6, "count", "table", "table", INC_STMT),
    q("gs25-t-is-effratio-2025", "Using the consolidated statements of earnings, what was the efficiency ratio (total operating expenses divided by total net revenues) in 2025, as a percentage?",
      round(inc["opex"][0] / inc["netrev"][0] * 100, 2), "pct", "table", "derived", INC_STMT, REL1),
    q("gs25-t-is-nii-growth", "Using the consolidated statements of earnings, by what percentage did net interest income grow from 2024 to 2025?",
      pct(inc["nii"][0], inc["nii"][1]), "pct", "table", "derived", INC_STMT, REL1),
    q("gs25-t-is-taxrate-2025", "Using the consolidated statements of earnings, what was the effective tax rate (provision for taxes divided by pre-tax earnings) in 2025, as a percentage?",
      round(inc["tax"][0] / inc["pretax"][0] * 100, 2), "pct", "table", "derived", INC_STMT, REL1),
    q("gs25-t-is-compratio-2024", "Using the consolidated statements of earnings, what were compensation and benefits expenses as a percentage of total net revenues in 2024?",
      round(inc["comp"][1] / inc["netrev"][1] * 100, 2), "pct", "table", "derived", INC_STMT, REL1),
    q("gs25-t-is-mm-change", "Using the consolidated statements of earnings, by how much did market making revenues change from 2023 to 2025, in $ millions?",
      inc["mm"][0] - inc["mm"][2], "usd_mn", "table", "derived", INC_STMT),
    q("gs25-t-is-ib-share-2025", "Using the consolidated statements of earnings, what share of total net revenues came from investment banking in 2025, as a percentage?",
      round(inc["ib"][0] / inc["netrev"][0] * 100, 2), "pct", "table", "derived", INC_STMT, REL1),
    q("gs25-t-is-ib-im-2025", "Using the consolidated statements of earnings, what were investment banking and investment management revenues combined in 2025, in $ millions?",
      inc["ib"][0] + inc["im"][0], "usd_mn", "table", "derived", INC_STMT),

    # ---- p91 Financial Overview and net revenues by line item -------------------
    q("gs25-t-ov-roe-2025", "Per the financial overview table, what was ROE in 2025?",
      15.0, "pct", "table", "table", OVERVIEW),
    q("gs25-t-ov-rote-2024", "Per the financial overview table, what was ROTE in 2024?",
      13.5, "pct", "table", "table", OVERVIEW),
    q("gs25-t-ov-payout-2023", "Per the financial overview table, what was the dividend payout ratio in 2023?",
      45.9, "pct", "table", "table", OVERVIEW),
    q("gs25-t-ov-roe-change", "Using the financial overview table, by how many percentage points did ROE change from 2023 to 2025?",
      round(15.0 - 7.5, 1), "pct", "table", "derived", OVERVIEW),
    q("gs25-t-nr-opt-2025", "Per the table of net revenues by line item, what were other principal transactions revenues in 2025, in $ millions?",
      1592, "usd_mn", "table", "table", NETREV_LINE),

    # ---- p96 segment operating results -----------------------------------------
    q("gs25-t-seg-gbm-rev-2025", "Per the segment operating results table, what were Global Banking & Markets net revenues in 2025, in $ millions?",
      gbm_rev[0], "usd_mn", "table", "table", SEGMENT),
    q("gs25-t-seg-awm-pretax-2024", "Per the segment operating results table, what were Asset & Wealth Management pre-tax earnings in 2024, in $ millions?",
      awm_pretax[1], "usd_mn", "table", "table", SEGMENT),
    q("gs25-t-seg-ps-pcl-2025", "Per the segment operating results table, what was the Platform Solutions provision for credit losses in 2025, in $ millions?",
      -1380, "usd_mn", "table", "table", SEGMENT, notes="Printed as (1,380)."),
    q("gs25-t-seg-gbm-roe-2023", "Per the segment operating results table, what was the Global Banking & Markets return on average common equity in 2023?",
      11.3, "pct", "table", "table", SEGMENT),
    q("gs25-t-seg-ps-roe-2024", "Per the segment operating results table, what was the Platform Solutions return on average common equity in 2024?",
      -17.4, "pct", "table", "table", SEGMENT, notes="Printed as (17.4) %."),
    q("gs25-t-seg-gbm-share-2025", "Using the segment operating results table, what percentage of total firm net revenues came from Global Banking & Markets in 2025?",
      round(gbm_rev[0] / inc["netrev"][0] * 100, 2), "pct", "table", "derived", SEGMENT, REL1),
    q("gs25-t-seg-awm-margin-2025", "Using the segment operating results table, what was the Asset & Wealth Management pre-tax margin (pre-tax earnings divided by net revenues) in 2025, as a percentage?",
      round(awm_pretax[0] / awm_rev[0] * 100, 2), "pct", "table", "derived", SEGMENT, REL1),
    q("gs25-t-seg-gbm-growth", "Using the segment operating results table, by what percentage did Global Banking & Markets net revenues grow from 2024 to 2025?",
      pct(gbm_rev[0], gbm_rev[1]), "pct", "table", "derived", SEGMENT, REL1),

    # ---- cross-modal: chart ($bn) + segment table ($mn) ---------------------------
    q("gs25-m-fin-of-gbm-2025", "Using total financing net revenues for 2025 from the financing chart and Global Banking & Markets net revenues for 2025 from the segment table, what percentage of Global Banking & Markets net revenues came from FICC and Equities financing?",
      round(11.45 / (gbm_rev[0] / 1000) * 100, 2), "pct", "cross", "derived", [FINANCING, SEGMENT], REL1,
      notes="Chart is in $bn, table in $mn: 11.45 / 41.453."),
    q("gs25-m-durable-of-awm-2025", "Using total durable revenues for 2025 from the 'More Durable Revenues Across AWM' chart and Asset & Wealth Management net revenues for 2025 from the segment table, what percentage of AWM net revenues were durable revenues?",
      round(sum(awm[2025]) / (awm_rev[0] / 1000) * 100, 2), "pct", "cross", "derived", [AWM_DURABLE, SEGMENT], REL1,
      notes="14.89 / 16.679."),

    # ---- unanswerable -------------------------------------------------------------
    q("gs25-u-is-eps-2022", "Per the consolidated statements of earnings, what was diluted earnings per common share in 2022?",
      "CANNOT_DETERMINE", "", "table", "unanswerable", INC_STMT, answer_type="unanswerable"),
    q("gs25-u-seg-awm-2022", "Per the segment operating results table, what were Asset & Wealth Management net revenues in 2022?",
      "CANNOT_DETERMINE", "", "table", "unanswerable", SEGMENT, answer_type="unanswerable"),
]

assert len({i["id"] for i in items}) == len(items), "duplicate ids"
# Sanity invariants on transcribed chart labels (stacked segments sum to printed totals).
for y, tot in {2021: 6.03, 2022: 7.20, 2023: 7.89, 2024: 9.28, 2025: 11.45}.items():
    assert abs(sum(fin[y]) - tot) < 0.006, y
for y, tot in {2021: 9.40, 2022: 11.23, 2023: 12.06, 2024: 13.30, 2025: 14.89}.items():
    assert abs(sum(awm[y]) - tot) < 0.006, y
# income statement identities (printed totals), all three years
for i in range(3):
    assert inc["netrev"][i] - inc["opex"][i] - (-1113, 1348, 1028)[i] == inc["pretax"][i], i

with open(OUT, "w", encoding="utf-8") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
print(f"wrote {len(items)} items -> {OUT}")
