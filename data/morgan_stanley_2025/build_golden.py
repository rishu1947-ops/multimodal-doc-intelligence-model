"""Build the held-out TEST set: Morgan Stanley 2025 shareholder letter and Form 10-K (Phase 3).

Locked set: run it only at the end of a phase (docs/next-steps-plan.md), never while developing.
Questions are written in natural wording only (they do not name the chart or table).

Every gold value is either printed in the PDF (native text layer) or derived from printed values
by the arithmetic shown here; derived items record their printed `inputs` so check_golden.py and
the evaluator (values@k) can find them. All items start as verified=False until a person signs
them off (VERIFIED below). `alt_evidence`: other places that print the same value (counted by region@k / hit@k).

bbox = [x0, y0, x1, y1] in PDF points (pages are 612 x 792), taken from the region index
(docintel.vanilla.regions) so a gold box matches what retrieval can return. Run:
    python data/morgan_stanley_2025/build_golden.py
PDFs (not in git): see data/morgan_stanley_2025/README.md.
"""
import json
from pathlib import Path

LET = "data/morgan_stanley_2025/pdf/ms-2025-shareholder-letter.pdf"
TENK = "data/morgan_stanley_2025/pdf/ms-2025-10k.pdf"
OUT = Path(__file__).with_name("golden_test.jsonl")


def R(page, bbox, kind):
    return {"page": page, "bbox": bbox, "kind": kind}


# ---- evidence regions: shareholder letter -------------------------------------
L_EPS = R(4, [44, 505, 290, 746], "chart")            # Diluted EPS 2016-2025 bars + averages
L_ROTCE = R(4, [314, 505, 559, 725], "chart")         # ROTCE 2016-2025 bars + averages
L_WM = R(5, [44, 506, 287, 745], "chart")             # client relationships; advisor-led flows
L_GLOBAL = R(9, [44, 452, 569, 726], "chart")         # regional growth, international revenue
L_FIN = R(3, [315, 248, 567, 353], "text")            # 2025 financial performance paragraph
L_WM_TXT = R(4, [315, 332, 569, 414], "text")         # Wealth Management segment review
L_IS_TXT = R(6, [315, 151, 569, 270], "text")         # Institutional Securities
L_IM_TXT = R(7, [45, 270, 297, 377], "text")          # Parametric, alternatives
L_CAP_TXT = R(7, [314, 344, 566, 436], "text")        # CET1 vs requirements
L_NNA_TXT = R(5, [45, 188, 296, 281], "text")         # five-year NNA
L_GLOBAL_TXT = R(8, [315, 404, 566, 508], "text")     # employees, international share
L_GOALS = R(12, [306, 237, 533, 511], "text")         # firmwide goals graphic
L_DIV = R(3, [315, 560, 535, 581], "text")
L_WALLET = R(3, [45, 698, 228, 707], "text")
L_LIQ = R(3, [315, 661, 525, 683], "text")
L_DEP = R(3, [315, 697, 493, 707], "text")

# ---- evidence regions: Form 10-K ------------------------------------------------
NR27 = R(27, [317, 63, 557, 242], "chart")            # net revenues 2023-25
NI27 = R(27, [317, 236, 557, 382], "chart")           # net income applicable to MS
EPS27 = R(27, [317, 403, 557, 552], "chart")          # diluted EPS
NIE28 = R(28, [45, 54, 295, 249], "chart")            # non-interest expenses, comp / non-comp
SEGREV28 = R(28, [317, 80, 567, 293], "chart")        # net revenues by segment
SEGNI28 = R(28, [317, 286, 567, 466], "chart")        # net income by segment
REGION29 = R(29, [45, 53, 297, 263], "chart")         # net revenues by region
VARHIST64 = R(64, [45, 135, 297, 391], "chart")       # histogram of daily total Management VaR
NTR64 = R(64, [45, 374, 297, 599], "chart")           # histogram of daily net trading revenues
SEL29 = R(29, [47, 438, 299, 614], "table")           # selected financial information
SEL29B = R(29, [319, 55, 571, 298], "table")          # balance sheet data, capital ratios
NONGAAP30 = R(30, [319, 113, 568, 309], "table")      # DCP-adjusted revenues / compensation
TCE30 = R(30, [317, 347, 568, 690], "table")          # tangible equity, segment ROE / ROTCE
ISIS34 = R(34, [47, 94, 299, 347], "table")           # Institutional Securities income statement
IBVOL34 = R(34, [47, 407, 294, 449], "table")         # investment banking volumes
EQFI34 = R(34, [319, 116, 566, 356], "table")         # Equity and Fixed Income net revenues
WMIS36 = R(36, [47, 87, 295, 266], "table")           # Wealth Management income statement
WMMET36 = R(36, [47, 319, 293, 447], "table")         # Wealth Management metrics
ADV36 = R(36, [319, 150, 563, 239], "table")          # advisor-led channel
SELF36 = R(36, [319, 340, 563, 413], "table")         # self-directed channel
WORK36 = R(36, [317, 505, 569, 570], "table")         # workplace channel
FBROLL37 = R(37, [319, 71, 566, 430], "table")        # fee-based client assets rollforwards
FEE37 = R(37, [319, 527, 566, 611], "table")          # WM average fee rates
IMIS39 = R(39, [47, 96, 299, 288], "table")           # Investment Management income statement
AUMROLL39 = R(39, [319, 124, 566, 476], "table")      # AUM rollforwards
AVGAUM40 = R(40, [47, 72, 293, 147], "table")         # average AUM
IMFEE40 = R(40, [47, 181, 293, 255], "table")         # IM average fee rates
AVGCE56 = R(56, [47, 538, 295, 601], "table")         # average common equity attribution
VAR63 = R(63, [319, 294, 566, 556], "table")          # 95%/one-day Management VaR
CSRS64 = R(64, [319, 152, 566, 198], "table")         # credit spread risk sensitivity
WMNII64 = R(64, [319, 337, 567, 417], "table")        # WM net interest income sensitivity
IS80 = R(80, [47, 57, 566, 501], "table")             # consolidated income statement
BS81 = R(81, [45, 58, 564, 397], "table")             # consolidated balance sheet
EQ81 = R(81, [45, 441, 565, 616], "table")            # equity section
ROE27_TXT = R(27, [45, 180, 298, 202], "text")
SEV28_TXT = R(28, [54, 343, 298, 519], "text")        # severance costs
ASIA29_TXT = R(29, [45, 367, 298, 413], "text")
CLIENT29_FN = R(29, [317, 438, 569, 468], "text")     # footnote 8: WM assets inside IM AUM
IB34_TXT = R(34, [45, 600, 298, 634], "text")
PARAM39_FN = R(39, [317, 630, 569, 659], "text")      # footnote 6: Parametric long-term AUM
VAR62_TXT = R(62, [317, 567, 570, 674], "text")       # Management VaR definition
LOSS64_TXT = R(64, [45, 53, 298, 124], "text")        # trading loss days

# ids a person has checked against the PDF (README: "Sign-off"); everything else stays verified=False
VERIFIED: set[str] = set()

EXACT = {"type": "exact"}
REL1 = {"type": "rel", "value": 0.01}     # derived arithmetic on printed values (rounding slack)


def q(id, doc, question, answer, unit, modality, source, evidence, tolerance=EXACT,
      answer_type="numeric", aliases=None, inputs=None, alt=None, notes=""):
    ev = evidence if isinstance(evidence, list) else [evidence]
    if source == "unanswerable":
        answer, answer_type, unit = "CANNOT_DETERMINE", "unanswerable", ""
    return {
        "id": id, "doc": doc, "question": question, "answer": answer,
        "answer_type": answer_type, "aliases": aliases or [], "unit": unit,
        "tolerance": tolerance if answer_type == "numeric" else None,
        "modality": modality, "source": source, "evidence": ev,
        "alt_evidence": alt or [], "inputs": inputs or [],
        "verified": id in VERIFIED, "split": "test", "notes": notes,
    }


def pct(a, b):  # growth of a over b, in %
    return round((a / b - 1) * 100, 2)


def share(a, b):  # a as a % of b
    return round(a / b * 100, 2)


def L(id, *a, **k):
    return q("ms25-l-" + id, LET, *a, **k)


def K(id, *a, **k):
    return q("ms25-k-" + id, TENK, *a, **k)


items = [
    # =========================== shareholder letter ===========================
    # ---- p4 diluted EPS chart -------------------------------------------------
    L("c-eps-2016", "What was Morgan Stanley's diluted EPS in 2016?", 2.92, "usd", "chart", "printed_label", L_EPS),
    L("c-eps-2021", "What diluted earnings per share did Morgan Stanley report for 2021?", 8.03, "usd", "chart",
      "printed_label", L_EPS),
    L("c-eps-avg-1620", "What was the average diluted EPS over 2016 to 2020?", 4.47, "usd", "chart",
      "printed_label", L_EPS),
    L("c-eps-avg-2125", "What was average diluted EPS across 2021 to 2025?", 7.50, "usd", "chart",
      "printed_label", L_EPS),
    L("c-eps-growth", "By what percentage did diluted EPS grow from 2016 to 2025?", pct(10.21, 2.92), "pct",
      "chart", "derived", L_EPS, REL1, inputs=[2.92, 10.21]),
    L("c-eps-cagr", "What was the compound annual growth rate of diluted EPS from 2016 to 2025?",
      round(((10.21 / 2.92) ** (1 / 9) - 1) * 100, 2), "pct", "chart", "derived", L_EPS, REL1,
      inputs=[2.92, 10.21], notes="9 compounding years."),
    L("c-eps-low", "Between 2021 and 2025, in which year was diluted EPS lowest?", "2023", "", "chart",
      "printed_label", L_EPS, answer_type="text", notes="2023: 5.18."),
    # ---- p4 ROTCE chart ---------------------------------------------------------
    L("c-rotce-2017", "What was return on tangible common equity in 2017?", 9.2, "pct", "chart", "printed_label",
      L_ROTCE),
    L("c-rotce-2021", "What was ROTCE in 2021?", 19.8, "pct", "chart", "printed_label", L_ROTCE),
    L("c-rotce-avg-1620", "What was the average ROTCE in 2016 to 2020?", 12.1, "pct", "chart", "printed_label",
      L_ROTCE),
    L("c-rotce-avg-2125", "What was the average return on tangible common equity over 2021 to 2025?", 17.6, "pct",
      "chart", "printed_label", L_ROTCE),
    L("c-rotce-pts", "By how many percentage points did ROTCE improve from 2016 to 2025?", round(21.6 - 9.3, 2),
      "pct", "chart", "derived", L_ROTCE, REL1, inputs=[9.3, 21.6]),
    L("c-rotce-avgdiff", "How many percentage points higher was average ROTCE in 2021 to 2025 than in 2016 to 2020?",
      round(17.6 - 12.1, 2), "pct", "chart", "derived", L_ROTCE, REL1, inputs=[12.1, 17.6]),
    L("c-rotce-first15", "In which year did ROTCE first exceed 15%?", "2020", "", "chart", "printed_label", L_ROTCE,
      answer_type="text", notes="2016-2019 at or below 13.5; 2020: 15.2."),
    # ---- p5 Wealth Management charts ---------------------------------------------
    L("c-rel-2025", "How many core client relationships did Wealth Management have in 2025, in millions?", 20,
      "count", "chart", "printed_label", L_WM),
    L("c-rel-2020", "How many million core client relationships did Wealth Management have in 2020?", 13, "count",
      "chart", "printed_label", L_WM),
    L("c-flows-avg", "What were average annual advisor-led flows from Workplace and E*TRADE over 2020 to 2024?", 60,
      "usd_bn", "chart", "printed_label", L_WM),
    L("c-flows-up", "By what percentage did 2025 advisor-led flows from Workplace and E*TRADE exceed the 2020-24 average?",
      pct(100, 60), "pct", "chart", "derived", L_WM, REL1, inputs=[60, 100]),
    L("c-rel-growth", "By what percentage did Wealth Management core client relationships grow from 2020 to 2025?",
      pct(20, 13), "pct", "chart", "derived", L_WM, REL1, inputs=[13, 20]),
    # ---- p9 global scale graphic ---------------------------------------------------
    L("c-asia-growth", "How much has revenue in Asia grown since 2023, in percent?", 50, "pct", "chart",
      "printed_label", L_GLOBAL, alt=[L_GLOBAL_TXT]),
    L("c-emea-growth", "By what percentage has EMEA revenue grown since 2023?", 40, "pct", "chart", "printed_label",
      L_GLOBAL, alt=[L_GLOBAL_TXT]),
    L("c-intl-rev", "How much of Morgan Stanley's 2025 revenue was international?", 18, "usd_bn", "chart",
      "printed_label", L_GLOBAL),
    L("c-intl-share", "What share of 2025 firmwide revenue came from international business?", 25, "pct", "chart",
      "printed_label", L_GLOBAL, notes="Text p8 says 'a quarter'."),
    L("c-countries", "In how many countries does Morgan Stanley have offices?", 42, "count", "chart",
      "printed_label", L_GLOBAL),
    L("c-staff-abroad", "How many full-time employees work outside the U.S.?", 30000, "count", "chart",
      "printed_label", L_GLOBAL, notes="Text p8 writes it in words (L_GLOBAL_TXT)."),
    # ---- text ------------------------------------------------------------------------
    L("t-wm-rev", "What were Wealth Management's full-year revenues in 2025?", 31.8, "usd_bn", "text", "text",
      L_WM_TXT),
    L("t-is-rev", "What record revenues did Institutional Securities deliver in 2025?", 33.1, "usd_bn", "text",
      "text", L_IS_TXT),
    L("t-parametric", "How much in assets under management does Parametric have?", 685, "usd_bn", "text", "text",
      L_IM_TXT),
    L("t-alts", "How much investable capital does the alternatives platform have?", 270, "usd_bn", "text", "text",
      L_IM_TXT),
    L("t-efficiency", "What was the firm's efficiency ratio in 2025?", 68.4, "pct", "text", "text", L_FIN),
    L("t-asset-add", "How much did client assets increase during 2025?", 1.4, "usd_tn", "text", "text", L_FIN),
    L("t-nna-5y", "How much net new assets has Wealth Management gathered over the last five years?", 1.6, "usd_tn",
      "text", "text", L_NNA_TXT),
    L("t-dividend", "What is the quarterly common dividend per share after the 2025 increase?", 1.00, "usd", "text",
      "text", L_DIV),
    L("t-wallet", "What was Morgan Stanley's equities revenue wallet share in 2025?", 22.1, "pct", "text", "text",
      L_WALLET),
    L("t-liquidity", "What were average global liquidity resources at the end of 2025?", 386, "usd_bn", "text",
      "text", L_LIQ),
    L("t-deposits", "How large were Wealth Management deposits at the end of 2025?", 408, "usd_bn", "text", "text",
      L_DEP),
    L("t-cet1-buffer", "By how many basis points did the CET1 ratio exceed regulatory requirements at year-end?", 300,
      "bps", "text", "text", L_CAP_TXT, notes="'more than 300 basis points'."),
    L("t-employees", "How many employees does Morgan Stanley have globally?", 83000, "count", "text", "text",
      L_GLOBAL_TXT),
    L("t-goal-wm", "What pre-tax margin does the firm target for Wealth Management?", 30, "pct", "text", "text",
      L_GOALS),
    L("t-goal-eff", "What efficiency ratio is the firm aiming for?", 70, "pct", "text", "text", L_GOALS),
    # ---- cross (two places in the letter) ----------------------------------------------
    L("m-wm-gap", "How many percentage points short of its goal was Wealth Management's 2025 pre-tax margin?",
      round(30 - 29.3, 2), "pct", "cross", "derived", [L_WM_TXT, L_GOALS], REL1, inputs=[29.3, 30]),
    L("m-rotce-goal", "By how many percentage points did 2025 ROTCE beat the firm's ROTCE goal?", round(21.6 - 20, 2),
      "pct", "cross", "derived", [L_ROTCE, L_GOALS], REL1, inputs=[21.6, 20]),
    L("m-eff-goal", "How many percentage points better than its goal was the 2025 efficiency ratio?",
      round(70 - 68.4, 2), "pct", "cross", "derived", [L_FIN, L_GOALS], REL1, inputs=[68.4, 70]),
    # ---- unanswerable --------------------------------------------------------------------
    L("u-eps-2015", "What was diluted EPS in 2015?", None, "", "chart", "unanswerable", L_EPS),
    L("u-rel-2022", "How many core client relationships did Wealth Management have in 2022?", None, "", "chart",
      "unanswerable", L_WM),
    L("u-rotce-2026", "What was ROTCE in 2026?", None, "", "chart", "unanswerable", L_ROTCE),

    # ================================ Form 10-K ================================
    # ---- p27-29 bar charts ---------------------------------------------------------
    K("c-nr-2023", "What were Morgan Stanley's net revenues in 2023?", 54143, "usd_mn", "chart", "printed_label",
      NR27, alt=[SEGREV28, SEL29, IS80]),
    K("c-ni-2024", "What was net income applicable to Morgan Stanley in 2024?", 13390, "usd_mn", "chart",
      "printed_label", NI27, alt=[SEGNI28, IS80]),
    K("c-eps-2023", "What were earnings per diluted share in 2023?", 5.18, "usd", "chart", "printed_label", EPS27,
      alt=[SEL29, IS80]),
    K("c-nr-growth", "By what percentage did net revenues grow from 2023 to 2025?", pct(70645, 54143), "pct",
      "chart", "derived", NR27, REL1, inputs=[54143, 70645], alt=[SEGREV28, SEL29, IS80]),
    K("c-nie-2024", "What were total non-interest expenses in 2024?", 43901, "usd_mn", "chart", "printed_label",
      NIE28, alt=[IS80]),
    K("c-noncomp-2023", "What were non-compensation expenses in 2023?", 17240, "usd_mn", "chart", "printed_label",
      NIE28),
    K("c-comp-share", "What share of 2025 non-interest expenses was compensation and benefits?",
      share(29216, 48342), "pct", "chart", "derived", NIE28, REL1, inputs=[29216, 48342], alt=[IS80]),
    K("c-wm-nr-2023", "What were Wealth Management net revenues in 2023?", 26268, "usd_mn", "chart",
      "printed_label", SEGREV28, alt=[WMIS36, NONGAAP30]),
    K("c-im-nr-2024", "What were Investment Management net revenues in 2024?", 5861, "usd_mn", "chart",
      "printed_label", SEGREV28, alt=[IMIS39]),
    K("c-is-share", "What percentage of 2025 firm net revenues came from Institutional Securities?",
      share(33080, 70645), "pct", "chart", "derived", SEGREV28, REL1, inputs=[33080, 70645]),
    K("c-is-growth", "By what percentage did Institutional Securities net revenues grow from 2023 to 2025?",
      pct(33080, 23060), "pct", "chart", "derived", SEGREV28, REL1, inputs=[23060, 33080], alt=[ISIS34]),
    K("c-elim", "By how much did the sum of the three segments' 2025 net revenues exceed firm net revenues?",
      33080 + 31754 + 6525 - 70645, "usd_mn", "chart", "derived", SEGREV28, EXACT,
      inputs=[33080, 31754, 6525, 70645], notes="Intersegment eliminations (chart footnote)."),
    K("c-is-ni-2023", "What net income applicable to Morgan Stanley did Institutional Securities earn in 2023?",
      3453, "usd_mn", "chart", "printed_label", SEGNI28, alt=[ISIS34]),
    K("c-im-ni-2025", "What was Investment Management's net income applicable to Morgan Stanley in 2025?", 1122,
      "usd_mn", "chart", "printed_label", SEGNI28, alt=[IMIS39]),
    K("c-wm-ni-share", "What share of 2025 net income applicable to Morgan Stanley came from Wealth Management?",
      share(7130, 16861), "pct", "chart", "derived", SEGNI28, REL1, inputs=[7130, 16861]),
    K("c-asia-2025", "What were net revenues in Asia in 2025?", 9420, "usd_mn", "chart", "printed_label", REGION29),
    K("c-emea-2023", "What were EMEA net revenues in 2023?", 6058, "usd_mn", "chart", "printed_label", REGION29),
    K("c-americas-2024", "How much net revenue did the Americas generate in 2024?", 46929, "usd_mn", "chart",
      "printed_label", REGION29),
    K("c-asia-growth", "By what percentage did Asia net revenues grow in 2025?", pct(9420, 7635), "pct", "chart",
      "derived", REGION29, REL1, inputs=[7635, 9420], alt=[ASIA29_TXT], notes="Text prints 23%."),
    K("c-intl-share", "What share of 2025 net revenues came from outside the Americas?",
      share(8328 + 9420, 70645), "pct", "chart", "derived", REGION29, REL1, inputs=[8328, 9420, 70645]),
    K("c-emea-vs-asia", "In 2025, which region earned more net revenues, EMEA or Asia?", "Asia", "", "chart",
      "printed_label", REGION29, answer_type="text"),
    # ---- p64 histograms ---------------------------------------------------------------
    K("c-var-5055", "On how many trading days in 2025 was total Management VaR between $50 and $55 million?", 95,
      "count", "chart", "printed_label", VARHIST64),
    K("c-var-low", "On how many days in 2025 was daily total Management VaR below $40 million?", 5, "count",
      "chart", "printed_label", VARHIST64),
    K("c-var-55up", "On how many days in 2025 was total Management VaR $55 million or more?", 55 + 27, "count",
      "chart", "derived", VARHIST64, EXACT, inputs=[55, 27]),
    K("c-ntr-loss", "On how many days in 2025 did the firm have net trading losses?", 6, "count", "chart",
      "printed_label", NTR64, notes="Text p64 says 'six trading loss days' (LOSS64_TXT)."),
    K("c-ntr-mode", "Which range of daily net trading revenues occurred most often in 2025?", "$50 to $75", "",
      "chart", "printed_label", NTR64, answer_type="text",
      aliases=["50 to 75", "50-75", "$50-$75", "50 and 75", "$50 and $75"], notes="79 days."),
    K("c-ntr-100up", "On how many days in 2025 did daily net trading revenues exceed $100 million?", 20 + 4 + 5,
      "count", "chart", "derived", NTR64, EXACT, inputs=[20, 4, 5]),
    K("c-ntr-days", "How many trading days does the 2025 distribution of daily net trading revenues cover?",
      6 + 28 + 68 + 79 + 50 + 20 + 4 + 5, "count", "chart", "derived", NTR64, EXACT,
      inputs=[6, 28, 68, 79, 50, 20, 4, 5]),

    # ---- p29 selected financial information --------------------------------------------
    K("t-roe-2025", "What was Morgan Stanley's return on equity in 2025?", 16.6, "pct", "table", "table", SEL29,
      alt=[ROE27_TXT]),
    K("t-etr-2024", "What was the effective tax rate in 2024?", 23.1, "pct", "table", "table", SEL29),
    K("t-margin-2023", "What was the firm's pre-tax margin in 2023?", 22, "pct", "table", "table", SEL29),
    K("t-im-margin-2025", "What was Investment Management's pre-tax margin in 2025?", 23, "pct", "table", "table",
      SEL29),
    K("t-is-margin-2023", "What was the pre-tax margin of Institutional Securities in 2023?", 19, "pct", "table",
      "table", SEL29),
    K("t-eff-2023", "What was the expense efficiency ratio in 2023?", 77, "pct", "table", "table", SEL29),
    K("t-earn-common-2023", "What were earnings applicable to Morgan Stanley common shareholders in 2023?", 8530,
      "usd_mn", "table", "table", SEL29, alt=[IS80]),
    K("t-roe-pts", "By how many percentage points did return on equity rise from 2023 to 2025?",
      round(16.6 - 9.4, 2), "pct", "table", "derived", SEL29, REL1, inputs=[9.4, 16.6]),
    K("t-bvps-2025", "What was book value per common share at the end of 2025?", 64.37, "usd", "table", "table",
      SEL29B),
    K("t-tbvps-2024", "What was tangible book value per common share at year-end 2024?", 44.57, "usd", "table",
      "table", SEL29B),
    K("t-staff-2024", "How many thousand employees did Morgan Stanley have worldwide at the end of 2024?", 80,
      "count", "table", "table", SEL29B),
    K("t-clients-2024", "What were total client assets at December 31, 2024?", 7860, "usd_bn", "table", "table",
      SEL29B),
    K("t-slr-2024", "What was the supplementary leverage ratio at the end of 2024?", 5.6, "pct", "table", "table",
      SEL29B),
    K("t-t1-adv-2025", "What was the Tier 1 capital ratio under the Advanced approach at December 31, 2025?", 18.0,
      "pct", "table", "table", SEL29B),
    K("t-cet1-2024", "What was the standardized Common Equity Tier 1 ratio at the end of 2024?", 15.9, "pct",
      "table", "table", SEL29B),
    K("t-loans-2025", "What were total loans at the end of 2025?", 289038, "usd_mn", "table", "table", SEL29B),
    K("t-liq-2024", "What were average liquidity resources for the three months ended December 31, 2024?", 345440,
      "usd_mn", "table", "table", SEL29B),
    K("t-shares-2025", "How many common shares were outstanding at year-end 2025, in millions?", 1583, "count",
      "table", "table", SEL29B),
    K("t-tbvps-growth", "By what percentage did tangible book value per share grow during 2025?",
      pct(50.00, 44.57), "pct", "table", "derived", SEL29B, REL1, inputs=[44.57, 50.00]),
    K("t-clients-add", "By how much did total client assets increase during 2025?", 9276 - 7860, "usd_bn", "table",
      "derived", SEL29B, REL1, inputs=[7860, 9276]),
    K("t-borrow-growth", "By what percentage did borrowings increase in 2025?", pct(348935, 288819), "pct",
      "table", "derived", SEL29B, REL1, inputs=[288819, 348935], alt=[BS81]),
    K("t-cet1-chg", "By how many percentage points did the standardized CET1 ratio change during 2025?",
      round(15.0 - 15.9, 2), "pct", "table", "derived", SEL29B, REL1, inputs=[15.9, 15.0], notes="Negative."),
    # ---- p30 non-GAAP reconciliations ---------------------------------------------------
    K("t-adj-nr-2025", "What were net revenues excluding DCP mark-to-market (non-GAAP) in 2025?", 70174, "usd_mn",
      "table", "table", NONGAAP30),
    K("t-wm-adj-comp-2024", "What was Wealth Management's adjusted compensation expense (non-GAAP) in 2024?",
      14776, "usd_mn", "table", "table", NONGAAP30),
    K("t-adj-comp-ratio", "What was adjusted compensation expense as a percentage of adjusted net revenues in 2025?",
      share(28452, 70174), "pct", "table", "derived", NONGAAP30, REL1, inputs=[28452, 70174]),
    K("t-goodwill-2023", "How much goodwill and net intangible assets were deducted from common equity at the end of 2023?",
      23761, "usd_mn", "table", "table", TCE30, notes="Printed as (23,761)."),
    K("t-avg-tce-2025", "What was average tangible common equity in 2025?", 75124, "usd_mn", "table", "table",
      TCE30),
    K("t-wm-rotce-2025", "What was Wealth Management's ROTCE in 2025?", 43, "pct", "table", "table", TCE30),
    K("t-im-rotce-2024", "What return on tangible common equity did Investment Management earn in 2024?", 76, "pct",
      "table", "table", TCE30),
    K("t-is-avgce-2025", "How much average common equity was attributed to Institutional Securities in 2025?", 48.4,
      "usd_bn", "table", "table", TCE30, alt=[AVGCE56]),
    # ---- p34 Institutional Securities ---------------------------------------------------
    K("t-advisory-2025", "What were advisory revenues in 2025?", 2888, "usd_mn", "table", "table", ISIS34),
    K("t-eq-uw-2023", "What were equity underwriting revenues in 2023?", 889, "usd_mn", "table", "table", ISIS34),
    K("t-fi-uw-2024", "What were fixed income underwriting revenues in 2024?", 2193, "usd_mn", "table", "table",
      ISIS34),
    K("t-equity-2024", "What were Institutional Securities equity net revenues in 2024?", 12230, "usd_mn", "table",
      "table", ISIS34, alt=[EQFI34]),
    K("t-fi-2023", "What were fixed income net revenues in 2023?", 7673, "usd_mn", "table", "table", ISIS34,
      alt=[EQFI34]),
    K("t-is-comp-2025", "What were Institutional Securities compensation and benefits expenses in 2025?", 9785,
      "usd_mn", "table", "table", ISIS34),
    K("t-is-pcl-2023", "What was the Institutional Securities provision for credit losses in 2023?", 401, "usd_mn",
      "table", "table", ISIS34),
    K("t-is-other-chg", "By what percentage did Institutional Securities other revenues change in 2025?", -12, "pct",
      "table", "table", ISIS34, notes="Printed as (12)%."),
    K("t-is-taxrate", "What was the effective tax rate of Institutional Securities in 2025?", share(2430, 11237),
      "pct", "table", "derived", ISIS34, REL1, inputs=[2430, 11237]),
    K("t-is-compratio", "What were Institutional Securities compensation expenses as a percentage of its net revenues in 2025?",
      share(9785, 33080), "pct", "table", "derived", ISIS34, REL1, inputs=[9785, 33080]),
    K("t-uw-share", "What share of 2025 investment banking revenues came from underwriting?", share(4731, 7619),
      "pct", "table", "derived", ISIS34, REL1, inputs=[4731, 7619]),
    K("t-ma-2025", "What was the value of completed mergers and acquisitions in 2025?", 756, "usd_bn", "table",
      "table", IBVOL34),
    K("t-eq-offer-2023", "How large were equity and equity-related offerings in 2023?", 32, "usd_bn", "table",
      "table", IBVOL34),
    K("t-fi-offer-growth", "By what percentage did fixed income offering volumes grow in 2025?", pct(414, 326),
      "pct", "table", "derived", IBVOL34, REL1, inputs=[326, 414]),
    K("t-eq-fin-2025", "What were equity financing net revenues in 2025?", 7810, "usd_mn", "table", "table", EQFI34),
    K("t-eq-exec-2023", "What were equity execution services net revenues in 2023?", 5076, "usd_mn", "table",
      "table", EQFI34),
    K("t-fi-trading-2024", "How much fixed income trading revenue was there in 2024?", 8464, "usd_mn", "table",
      "table", EQFI34),
    K("t-eq-netint-2025", "What was the net interest component of equity net revenues in 2025?", -2939, "usd_mn",
      "table", "table", EQFI34, notes="Printed as (2,939)."),
    K("t-eq-fin-growth", "By what percentage did equity financing net revenues grow in 2025?", pct(7810, 5878),
      "pct", "table", "derived", EQFI34, REL1, inputs=[5878, 7810]),
    # ---- p36-37 Wealth Management ----------------------------------------------------------
    K("t-wm-am-2024", "What were Wealth Management asset management revenues in 2024?", 16501, "usd_mn", "table",
      "table", WMIS36),
    K("t-wm-nii-2023", "What was Wealth Management's net interest revenue in 2023?", 8118, "usd_mn", "table",
      "table", WMIS36),
    K("t-wm-pretax-2025", "What was Wealth Management's income before taxes in 2025?", 9293, "usd_mn", "table",
      "table", WMIS36),
    K("t-wm-pcl-chg", "By what percentage did Wealth Management's provision for credit losses change in 2025?", -24,
      "pct", "table", "table", WMIS36, notes="Printed as (24)%."),
    K("t-wm-margin", "What was Wealth Management's pre-tax margin in 2025, to one decimal place?",
      share(9293, 31754), "pct", "table", "derived", WMIS36, REL1, inputs=[9293, 31754]),
    K("t-wm-am-share", "What share of Wealth Management's 2025 net revenues came from asset management?",
      share(18627, 31754), "pct", "table", "derived", WMIS36, REL1, inputs=[18627, 31754]),
    K("t-wm-assets-2025", "What were Wealth Management total client assets at the end of 2025?", 7381, "usd_bn",
      "table", "table", WMMET36),
    K("t-dep-cost-2025", "What was the period-end annualized weighted average cost of deposits at December 31, 2025?",
      2.51, "pct", "table", "table", WMMET36),
    K("t-nna-2023", "What were Wealth Management net new assets in 2023?", 282.3, "usd_bn", "table", "table",
      WMMET36),
    K("t-nna-growth", "By what percentage did net new assets grow in 2025?", pct(356.3, 251.7), "pct", "table",
      "derived", WMMET36, REL1, inputs=[251.7, 356.3]),
    K("t-feebased-pct-2024", "What percentage of advisor-led client assets were fee-based at the end of 2024?", 49,
      "pct", "table", "table", ADV36),
    K("t-darts-2023", "What were daily average revenue trades in 2023, in thousands?", 759, "count", "table",
      "table", SELF36),
    K("t-households-2025", "How many self-directed households were there at the end of 2025, in millions?", 8.5,
      "count", "table", "table", SELF36),
    K("t-unvested-2024", "What were workplace unvested assets at year-end 2024?", 475, "usd_bn", "table", "table",
      WORK36),
    K("t-darts-growth", "By what percentage did daily average revenue trades rise in 2025?", pct(1029, 837), "pct",
      "table", "derived", SELF36, REL1, inputs=[837, 1029]),
    K("t-sma-inflows", "What were inflows into separately managed fee-based accounts in 2025?", 91, "usd_bn",
      "table", "table", FBROLL37),
    K("t-fb-market", "What was the market impact on total fee-based client assets in 2025?", 233, "usd_bn", "table",
      "table", FBROLL37),
    K("t-um-fee-2023", "What was the average fee rate on unified managed accounts in 2023, in basis points?", 92,
      "bps", "table", "table", FEE37),
    K("t-fb-netflow", "What were net flows (inflows less outflows) into total fee-based client assets in 2025?",
      454 - 281, "usd_bn", "table", "derived", FBROLL37, EXACT, inputs=[454, 281]),
    # ---- p39-40 Investment Management ---------------------------------------------------------
    K("t-im-perf-2024", "What was Investment Management's performance-based income and other revenue in 2024?", 234,
      "usd_mn", "table", "table", IMIS39),
    K("t-im-nie-2023", "What were Investment Management's total non-interest expenses in 2023?", 4528, "usd_mn",
      "table", "table", IMIS39),
    K("t-im-perf-chg", "By what percentage did Investment Management performance-based income and other grow in 2025?",
      95, "pct", "table", "table", IMIS39),
    K("t-im-compratio", "What were Investment Management compensation and benefits as a share of its net revenues in 2025?",
      share(2481, 6525), "pct", "table", "derived", IMIS39, REL1, inputs=[2481, 6525]),
    K("t-alt-aum-2025", "What was Alternatives and Solutions AUM at the end of 2025?", 703, "usd_bn", "table",
      "table", AUMROLL39),
    K("t-liq-inflows", "How much flowed into Liquidity and Overlay Services in 2025?", 2721, "usd_bn", "table",
      "table", AUMROLL39),
    K("t-aum-add", "By how much did total AUM increase during 2025?", 1895 - 1666, "usd_bn", "table", "derived",
      AUMROLL39, EXACT, inputs=[1666, 1895]),
    K("t-avg-aum-2024", "What was Investment Management's average AUM in 2024?", 1540, "usd_bn", "table", "table",
      AVGAUM40),
    K("t-fee-eq-2025", "What was the average fee rate on equity AUM in 2025?", 69, "bps", "table", "table",
      IMFEE40),
    K("t-fee-total-2023", "What was the overall average fee rate in Investment Management in 2023?", 34, "bps",
      "table", "table", IMFEE40),
    K("t-alt-avg-growth", "By what percentage did average Alternatives and Solutions AUM grow in 2025?",
      pct(640, 557), "pct", "table", "derived", AVGAUM40, REL1, inputs=[557, 640]),
    # ---- p63-64 market risk -------------------------------------------------------------------
    K("t-var-avg-2025", "What was average total Management VaR in 2025?", 52, "usd_mn", "table", "table", VAR63),
    K("t-var-eq-high", "What was the highest equity price VaR in 2025?", 44, "usd_mn", "table", "table", VAR63),
    K("t-var-ir-2024", "What was the average interest rate and credit spread VaR in 2024?", 31, "usd_mn", "table",
      "table", VAR63),
    K("t-var-credit-end", "What was credit portfolio VaR at the end of 2025?", 14, "usd_mn", "table", "table",
      VAR63),
    K("t-var-chg", "By how much did average total Management VaR increase in 2025?", 52 - 49, "usd_mn", "table",
      "derived", VAR63, EXACT, inputs=[49, 52]),
    K("t-nii-up200", "How much would Wealth Management net interest income change under a +200 basis point rate shock, as of the end of 2025?",
      410, "usd_mn", "table", "table", WMNII64),
    K("t-nii-dn100-2024", "How would Wealth Management net interest income change under a 100 basis point rate cut, as of the end of 2024?",
      -371, "usd_mn", "table", "table", WMNII64, notes="Printed as (371)."),
    K("t-cs-sens", "What is the potential gain on borrowings carried at fair value for each 1 bp widening of the firm's credit spread, at the end of 2025?",
      59, "usd_mn", "table", "table", CSRS64),
    # ---- p80-81 financial statements ----------------------------------------------------------
    K("t-ib-2023", "What were investment banking revenues in 2023?", 4948, "usd_mn", "table", "table", IS80),
    K("t-trading-2025", "What were trading revenues in 2025?", 18556, "usd_mn", "table", "table", IS80),
    K("t-am-2024", "What were firmwide asset management revenues in 2024?", 22499, "usd_mn", "table", "table", IS80),
    K("t-int-exp-2025", "What was interest expense in 2025?", 49017, "usd_mn", "table", "table", IS80),
    K("t-prof-2023", "How much did Morgan Stanley spend on professional services in 2023?", 3058, "usd_mn", "table",
      "table", IS80),
    K("t-mktg-2025", "What were marketing and business development expenses in 2025?", 1173, "usd_mn", "table",
      "table", IS80),
    K("t-tax-2024", "What was the provision for income taxes in 2024?", 4067, "usd_mn", "table", "table", IS80),
    K("t-pref-2025", "How much were preferred stock dividends in 2025?", 612, "usd_mn", "table", "table", IS80),
    K("t-eps-basic-2024", "What was basic earnings per share in 2024?", 8.04, "usd", "table", "table", IS80),
    K("t-dil-shares-2023", "What was the average number of diluted common shares outstanding in 2023, in millions?",
      1646, "count", "table", "table", IS80),
    K("t-netint-growth", "By what percentage did net interest revenue grow in 2025?", pct(10046, 8611), "pct",
      "table", "derived", IS80, REL1, inputs=[8611, 10046]),
    K("t-etr-calc", "Based on income before taxes and the tax provision, what was the 2025 effective tax rate?",
      share(4929, 21954), "pct", "table", "derived", IS80, REL1, inputs=[4929, 21954], alt=[SEL29],
      notes="Selected data prints 22.5%."),
    K("t-trading-share", "What share of 2025 net revenues came from trading?", share(18556, 70645), "pct", "table",
      "derived", IS80, REL1, inputs=[18556, 70645]),
    K("t-mktg-growth", "By what percentage did marketing and business development expenses grow in 2025?",
      pct(1173, 965), "pct", "table", "derived", IS80, REL1, inputs=[965, 1173]),
    K("t-cash-2025", "How much cash and cash equivalents did Morgan Stanley hold at the end of 2025?", 111695,
      "usd_mn", "table", "table", BS81),
    K("t-trad-assets-2024", "What were trading assets at fair value at the end of 2024?", 331884, "usd_mn", "table",
      "table", BS81),
    K("t-goodwill-2025", "What was goodwill at year-end 2025?", 16726, "usd_mn", "table", "table", BS81),
    K("t-liab-2024", "What were total liabilities at December 31, 2024?", 1109643, "usd_mn", "table", "table", BS81),
    K("t-hfi-2025", "What were loans held for investment at the end of 2025?", 268720, "usd_mn", "table", "table",
      BS81),
    K("t-retained-2025", "What were retained earnings at the end of 2025?", 115091, "usd_mn", "table", "table",
      EQ81),
    K("t-nci-2024", "What were noncontrolling interests in equity at the end of 2024?", 917, "usd_mn", "table",
      "table", EQ81),
    K("t-equity-add", "By how much did total equity increase during 2025?", 112652 - 105428, "usd_mn", "table",
      "derived", EQ81, EXACT, inputs=[105428, 112652]),
    # ---- text ---------------------------------------------------------------------------------
    K("x-severance", "How much severance cost did the March 2025 workforce action cause?", 144, "usd_mn", "text",
      "text", SEV28_TXT),
    K("x-severance-is", "How much of the 2025 severance costs were recorded in Institutional Securities?", 78,
      "usd_mn", "text", "text", SEV28_TXT),
    K("x-loss-days-2024", "How many trading loss days did the firm have in 2024?", 11, "count", "text", "text",
      LOSS64_TXT),
    K("x-ib-growth", "By what percentage did investment banking net revenues increase in 2025?", 23, "pct", "text",
      "text", IB34_TXT, alt=[ISIS34]),
    K("x-var-conf", "At what confidence level is Management VaR computed?", 95, "pct", "text", "text", VAR62_TXT),
    K("x-param-2024", "What was Parametric's long-term AUM at the end of 2024?", 423, "usd_bn", "text", "text",
      PARAM39_FN),
    K("x-wm-in-im", "How much Wealth Management client assets were also counted in Investment Management AUM at the end of 2025?",
      350, "usd_bn", "text", "text", CLIENT29_FN),
    # ---- cross (two or more regions) -----------------------------------------------------------
    K("m-rotce-calc", "Using 2025 earnings applicable to common shareholders and average tangible common equity, what ROTCE do you get?",
      share(16249, 75124), "pct", "cross", "derived", [SEL29, TCE30], REL1, inputs=[16249, 75124]),
    K("m-pretax-gap", "In 2025, how much more pre-tax income did Institutional Securities earn than Wealth Management?",
      11237 - 9293, "usd_mn", "cross", "derived", [ISIS34, WMIS36], EXACT, inputs=[11237, 9293]),
    K("m-fee-yield", "Dividing 2025 Investment Management asset management fees by its average AUM, what fee yield in basis points results?",
      round(6068 / 1742e3 * 1e4, 2), "bps", "cross", "derived", [IMIS39, AVGAUM40], REL1, inputs=[6068, 1742],
      notes="$6,068 mn / $1,742 bn."),
    K("m-rev-per-staff", "What were 2025 net revenues per employee, in thousands of dollars?",
      round(70645 / 83, 2), "usd_k", "cross", "derived", [SEL29, SEL29B], REL1, inputs=[70645, 83],
      notes="Employees printed in thousands (83)."),
    K("m-leverage", "What was the ratio of total assets to total equity at the end of 2025?",
      round(1420270 / 112652, 2), "ratio", "cross", "derived", [BS81, EQ81], REL1, inputs=[1420270, 112652]),
    K("m-is-vs-wm-nr", "How much larger were Institutional Securities net revenues than Wealth Management's in 2025?",
      33080 - 31754, "usd_mn", "cross", "derived", [ISIS34, WMIS36], EXACT, inputs=[33080, 31754],
      alt=[SEGREV28]),
    # ---- unanswerable -------------------------------------------------------------------------
    K("u-nr-2022", "What were Morgan Stanley's net revenues in 2022?", None, "", "chart", "unanswerable", NR27),
    K("u-var-2023", "What was average total Management VaR in 2023?", None, "", "table", "unanswerable", VAR63),
    K("u-participants-2023", "How many workplace participants were there at the end of 2023?", None, "", "table",
      "unanswerable", WORK36),
    K("u-cet1-2026", "What will the standardized CET1 ratio be at the end of 2026?", None, "", "table",
      "unanswerable", SEL29B),
    K("u-asia-2022", "What were Asia net revenues in 2022?", None, "", "chart", "unanswerable", REGION29),
]


def main():
    ids = [it["id"] for it in items]
    dup = {i for i in ids if ids.count(i) > 1}
    assert not dup, f"duplicate ids: {dup}"
    with open(OUT, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"wrote {len(items)} items to {OUT}")
    print("doc:", dict(Counter("letter" if it["doc"] == LET else "10-K" for it in items)))
    print("modality:", dict(Counter(it["modality"] for it in items)))
    print("source:", dict(Counter(it["source"] for it in items)))


if __name__ == "__main__":
    main()
