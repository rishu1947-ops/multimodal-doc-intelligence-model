"""Real-chart derendering eval set: charts cropped from the GS 2025 Annual Report.

Never used for training (document-level split, report section 5). Gold tables come from the
PDF's native text layer (labelled charts) or the table printed next to the chart (stock graph).

    python data/charts_real/build_real.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from docintel import ingest  # noqa: E402
from docintel.derender import to_target_text  # noqa: E402

OUT = Path(__file__).parent
PDF = ROOT / "annual-report.pdf"
YRS = ["2021", "2022", "2023", "2024", "2025"]

charts = [
    {"id": "gs25-firmwide-rev", "page": 5, "bbox": [345, 100, 545, 335], "labels_printed": True,
     "target": {"title": "Firmwide Net Revenues", "unit": "$bn", "type": "stacked_bar", "x": ["2019", "2025"],
                "series": [{"name": "Net revenues", "values": [36.55, 58.28]},
                           {"name": "Impact from Apple Card transition", "values": [None, 2.26]}]}},
    {"id": "gs25-financing-rev", "page": 5, "bbox": [345, 428, 545, 695], "labels_printed": True,
     "target": {"title": "Financing Net Revenues in FICC and Equities", "unit": "$bn", "type": "stacked_bar", "x": YRS,
                "series": [{"name": "FICC financing", "values": [2.01, 2.87, 2.83, 3.78, 4.25]},
                           {"name": "Equities financing", "values": [4.02, 4.33, 5.06, 5.50, 7.20]}]}},
    {"id": "gs25-awm-durable", "page": 7, "bbox": [308, 474, 545, 715], "labels_printed": True,
     "target": {"title": "More Durable Revenues Across AWM", "unit": "$bn", "type": "stacked_bar", "x": YRS,
                "series": [{"name": "Private banking and lending", "values": [1.66, 2.46, 2.58, 2.88, 3.35]},
                           {"name": "Management and other fees", "values": [7.74, 8.77, 9.48, 10.42, 11.54]}]}},
    {"id": "gs25-stock-perf", "page": 261, "bbox": [34, 153, 290, 266], "labels_printed": False,
     "target": {"title": "Common stock performance", "unit": "$", "type": "line",
                "x": ["Dec-20", "Dec-21", "Dec-22", "Dec-23", "Dec-24", "Dec-25"],
                "series": [{"name": "The Goldman Sachs Group, Inc.", "values": [100.00, 147.59, 135.99, 157.63, 239.64, 375.30]},
                           {"name": "S&P 500 Index", "values": [100.00, 128.68, 105.36, 133.03, 166.29, 195.99]},
                           {"name": "S&P 500 Financials Index", "values": [100.00, 134.87, 120.61, 135.21, 176.45, 202.86]}]}},
]

# invariants: stacked segments sum to the printed totals
for c, tots in [(charts[1], [6.03, 7.20, 7.89, 9.28, 11.45]), (charts[2], [9.40, 11.23, 12.06, 13.30, 14.89])]:
    a, b = (s["values"] for s in c["target"]["series"])
    assert all(abs(x + y - t) < 0.006 for x, y, t in zip(a, b, tots)), c["id"]

(OUT / "images").mkdir(exist_ok=True)
with open(OUT / "real.jsonl", "w", encoding="utf-8") as f:
    for c in charts:
        img = f"images/{c['id']}.png"
        ingest.save_png(ingest.render_crop(PDF, c["page"], c["bbox"]), OUT / img)
        f.write(json.dumps({"id": c["id"], "image": img, "type": c["target"]["type"],
                            "labels_printed": c["labels_printed"], "target": c["target"],
                            "target_text": to_target_text(c["target"]), "source": f"p{c['page']}",
                            "pdf": "../../annual-report.pdf", "page": c["page"], "bbox": c["bbox"]},
                           ensure_ascii=False) + "\n")
print(f"wrote {len(charts)} real charts -> {OUT / 'real.jsonl'}")
