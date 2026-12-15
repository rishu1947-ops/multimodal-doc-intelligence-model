"""Check the Morgan Stanley test set against the PDFs' text layer (repeatable part of verification).

  printed_label / table / text : the gold value is printed inside the evidence region (and in
                                 every alt_evidence region)
  derived                      : every number in `inputs` is printed in the evidence regions
  text answers                 : the answer string is printed in the evidence
  unanswerable                 : no year asked in the question is printed in the evidence
Also: every evidence box is one of the regions the index can return (so region@k is reachable).

This catches transcription errors; it does not replace a person reading each question
(verified=true is a human sign-off). Run:
    python data/morgan_stanley_2025/check_golden.py
"""
import json
import re
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PAD = 6
GOLDEN = Path(__file__).with_name("golden_test.jsonl")


def region_text(doc, ev) -> str:
    p = doc[ev["page"] - 1]
    return " ".join(p.get_text("text", clip=fitz.Rect(ev["bbox"]) + (-PAD, -PAD, PAD, PAD)).split())


def printed_forms(v) -> set[str]:
    """Ways a number can be printed, sign dropped: 2.5 -> 2.5 / 2.50, 1234 -> 1234 / 1,234."""
    v = abs(float(v))
    out = set()
    for d in range(0, 3):
        s = f"{v:,.{d}f}"
        if float(s.replace(",", "")) == v:
            out |= {s, s.replace(",", "")}
    return out


def found(v, text: str) -> bool:
    """`v` is printed in `text` (a negative value may be printed in parentheses or with a minus)."""
    nums = {n.strip("()") for n in re.findall(r"\(?\d[\d,]*(?:\.\d+)?\)?", text)}
    return bool(printed_forms(v) & nums)


def check(item: dict, doc) -> str | None:
    ev, alt = item["evidence"], item.get("alt_evidence", [])
    text = " ".join(region_text(doc, e) for e in ev)
    src, ans = item["source"], item["answer"]
    if src == "unanswerable":
        years = re.findall(r"\b(?:19|20)\d\d\b", item["question"])
        return f"asked year {years} is printed" if any(y in text for y in years) else None
    if item["answer_type"] == "text":
        return None if str(ans) in text else f"'{ans}' not printed"
    if src == "derived":
        if not item.get("inputs"):
            return "derived item has no inputs"
        miss = [v for v in item["inputs"] if not found(v, text)]
        return f"inputs {miss} not printed" if miss else None
    if not found(ans, text):
        return f"{ans} not printed in evidence"
    bad_alt = [f"p{e['page']}" for e in alt if not found(ans, region_text(doc, e))]
    return f"{ans} not printed in alt {bad_alt}" if bad_alt else None


def region_boxes(pdf: Path) -> dict[int, list[list[float]]]:
    from docintel.vanilla.regions import RegionIndex
    out: dict[int, list] = {}
    for r in RegionIndex.load(pdf).regions:
        out.setdefault(r.page, []).append(r.bbox)
    return out


def reachable(ev: dict, boxes: dict) -> bool:
    return any(all(abs(a - b) <= 2 for a, b in zip(ev["bbox"], bb)) for bb in boxes.get(ev["page"], []))


def main() -> int:
    items = [json.loads(ln) for ln in open(GOLDEN, encoding="utf-8")]
    docs, boxes = {}, {}
    bad = 0
    for it in items:
        if it["doc"] not in docs:
            docs[it["doc"]] = fitz.open(ROOT / it["doc"])
            boxes[it["doc"]] = region_boxes(ROOT / it["doc"])
        err = check(it, docs[it["doc"]])
        lost = [f"p{e['page']}" for e in it["evidence"] + it.get("alt_evidence", [])
                if not reachable(e, boxes[it["doc"]])]
        if lost and not err:
            err = f"evidence box not a region: {lost}"
        bad += err is not None
        print(f"{'OK ' if err is None else 'BAD'} {it['id']:<28} {it['source']:<13} {err or ''}")
    print(f"\n{len(items) - bad}/{len(items)} items consistent with the PDFs")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
