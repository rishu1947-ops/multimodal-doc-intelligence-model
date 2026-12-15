"""Region building from layout boxes (synthetic page; no pymupdf4llm run needed)."""
import fitz

from docintel.vanilla.regions import RegionIndex, kind_hint, overlaps, page_regions


def make_page():
    doc = fitz.open()
    p = doc.new_page(width=600, height=800)
    p.insert_text((40, 40), "Consolidated Statements of Earnings", fontsize=10)      # page header
    p.insert_text((350, 100), "Firmwide Net Revenues ($bn)", fontsize=9)             # chart title
    for i, v in enumerate(["$36.55", "$58.28", "$60.54"]):                            # chart labels
        p.draw_rect(fitz.Rect(360 + 50 * i, 200, 390 + 50 * i, 300), color=(0, 0, 1), fill=(0.4, 0.5, 0.7))
        p.insert_text((360 + 50 * i, 195), v, fontsize=8)
    p.insert_text((360, 322), "Impact from Apple Card transition", fontsize=8)        # legend
    p.insert_text((40, 420), "Investment banking 9,348 7,738", fontsize=9)            # table
    p.insert_text((40, 600), "A long paragraph about revenues.", fontsize=9)
    boxes = [{"class": "page-header", "bbox": [35, 30, 300, 45]},
             {"class": "section-header", "bbox": [348, 90, 500, 104]},
             {"class": "picture", "bbox": [355, 140, 520, 305]},
             {"class": "text", "bbox": [355, 313, 520, 326]},
             {"class": "table", "bbox": [35, 410, 300, 430]},
             {"class": "text", "bbox": [35, 590, 300, 640]}]
    return doc, p, boxes


def test_page_regions_merge_chart_title_and_legend():
    doc, p, boxes = make_page()
    regs = page_regions(p, boxes)
    kinds = sorted(r.kind for r in regs)
    assert kinds == ["chart", "table", "text"]          # legend merged into the chart, not a text region
    chart = next(r for r in regs if r.kind == "chart")
    assert chart.title.startswith("Firmwide Net Revenues")
    assert overlaps(chart.bbox, [348, 90, 520, 326], 0.95)
    assert all("Consolidated Statements" in r.header for r in regs)


def test_region_index_search_and_kind_filter():
    doc, p, boxes = make_page()
    rx = RegionIndex(doc.name or "x.pdf", page_regions(p, boxes))
    assert rx.search("firmwide net revenues", k=1)[0][0].kind == "chart"
    assert rx.search("investment banking", k=3, kind="table")[0][0].kind == "table"


def test_kind_hint():
    assert kind_hint("In the 'Firmwide Net Revenues' chart, what ...") == "chart"
    assert kind_hint("Per the consolidated statements of earnings, what ...") == "table"
    assert kind_hint("Using A from the chart and B from the table, ...") is None
    assert kind_hint("What were net revenues in 2025?") is None


def make_table_page():
    """A long table (many rows, one of them asked about) and short paragraphs that repeat its words."""
    doc = fitz.open()
    p = doc.new_page(width=600, height=800)
    p.insert_text((40, 60), "$ in millions", fontsize=9)
    p.insert_text((300, 60), "2025", fontsize=9)
    p.insert_text((400, 60), "2024", fontsize=9)
    p.insert_text((40, 80), "Revenues", fontsize=9)
    labels = ["Investment banking", "Investment management", "Commissions and fees", "Market making",
              "Other principal transactions", "Interest income", "Interest expense", "Net interest income",
              "Provision for credit losses", "Compensation and benefits"]
    labels += [f"Other line item {i}" for i in range(20)]
    for i, lab in enumerate(labels):
        y = 100 + 16 * i
        p.insert_text((40, y), lab, fontsize=9)
        p.insert_text((300, y), f"{1000 + 37 * i:,}", fontsize=9)
        p.insert_text((400, y), f"{900 + 41 * i:,}", fontsize=9)
    p.insert_text((40, 640), "Compensation and benefits expenses were higher in 2025.", fontsize=9)
    p.insert_text((40, 700), "Compensation and benefits reflect strong 2025 performance.", fontsize=9)
    p.insert_text((40, 760), "We review compensation and benefits each year.", fontsize=9)
    boxes = [{"class": "table", "bbox": [35, 50, 450, 600]},
             {"class": "text", "bbox": [35, 630, 450, 645]},
             {"class": "text", "bbox": [35, 690, 450, 705]},
             {"class": "text", "bbox": [35, 750, 450, 765]}]
    return doc, p, boxes


def test_table_row_texts_carry_section_label_and_header():
    from docintel.vanilla.regions import table_row_texts
    doc, p, boxes = make_table_page()
    rows = table_row_texts(p, boxes[0]["bbox"])
    assert len(rows) == 30                                   # 'Revenues' and the header are not rows
    assert rows[0].startswith("Revenues Investment banking") and "2025" in rows[0]


def test_table_scores_as_its_best_row_and_table_slot():
    # ranking quality needs real corpus statistics and is measured on the golden set
    # (python -m docintel.vanilla eval --pipeline regions --retrieval-only); this checks the mechanics
    from docintel.vanilla.index import tokenize
    doc, p, boxes = make_table_page()
    regs = page_regions(p, boxes)
    q = "How much did the firm spend on compensation and benefits in 2025?"
    rows = RegionIndex("x.pdf", regs, units="rows")
    table = next(i for i, r in enumerate(regs) if r.kind == "table")
    unit_scores = [s for i, s in zip(rows.owner, rows.bm25.scores(q)) if i == table]
    assert len(unit_scores) == 30 and rows.region_scores(q)[table] == max(unit_scores)
    assert RegionIndex("x.pdf", regs, units="regions").owner == list(range(len(regs)))   # one unit each

    plain = [r.kind for r, _ in rows.search(q, k=2)]
    slotted = [r.kind for r, _ in rows.search(q, k=2, table_slot=True)]
    assert plain == ["text", "text"] and sorted(slotted) == ["table", "text"]
    assert [r.kind for r, _ in rows.search(q, k=3, kind="text")] == ["text"] * 3


def test_table_slot_never_replaces_a_chart():
    doc, p, boxes = make_page()
    regs = page_regions(p, boxes)
    rx = RegionIndex("x.pdf", regs)
    top = [r.kind for r, _ in rx.search("firmwide net revenues apple card", k=1, table_slot=True)]
    assert top == ["chart"]


def test_table_intro_is_the_sentence_above_that_mentions_a_table():
    from docintel.vanilla.regions import table_intro
    doc = fitz.open()
    p = doc.new_page(width=600, height=800)
    p.insert_text((40, 95), "The table below presents our average daily VaR.", fontsize=9)
    p.insert_text((40, 120), "Interest rates 70 72", fontsize=9)
    p.insert_text((40, 300), "Period-end VaR decreased in 2025.", fontsize=9)
    p.insert_text((40, 325), "Interest rates 61 66", fontsize=9)
    boxes = [{"class": "text", "bbox": [35, 85, 300, 100]}, {"class": "table", "bbox": [35, 110, 300, 130]},
             {"class": "text", "bbox": [35, 290, 300, 305]}, {"class": "table", "bbox": [35, 315, 300, 335]}]
    assert table_intro(p, boxes, 1) == "The table below presents our average daily VaR."
    assert table_intro(p, boxes, 3) == ""            # the paragraph above doesn't introduce a table


def test_glossary_reads_defined_abbreviations():
    from docintel.vanilla.regions import _long_form, glossary
    assert _long_form("our return on average tangible common equity", "ROTE") == \
        "return on average tangible common equity"
    assert _long_form("in Asset & Wealth Management", "AWM") == "Asset & Wealth Management"
    g = glossary(["Fixed Income, Currency and Commodities (FICC) and Marcus (Marcus) and (ROTE)"])
    assert g == {"ficc": ["fixed", "income", "currency", "and", "commodities"]}   # one capital, no long form: skipped


def test_abbreviation_matching_in_search():
    from docintel.vanilla.regions import Region
    regs = [Region(1, [0, 0, 1, 1], "text", text="Asset & Wealth Management (AWM) pre-tax margin was 25%"),
            Region(2, [0, 0, 1, 1], "table", text="AWM pre-tax earnings 4,127"),
            Region(3, [0, 0, 1, 1], "text", text="Net interest income rose")]
    ix = RegionIndex("x.pdf", regs, units="regions", abbreviations=True)
    assert "awm" in ix.tokens("asset & wealth management") and "wealth" in ix.tokens("AWM earnings")
    plain = RegionIndex("x.pdf", regs, units="regions")
    assert plain.tokens("AWM earnings") == ["awm", "earnings"]
