"""Morgan Stanley test set: schema checks that need no PDF (the PDFs are not in git)."""
import json
from pathlib import Path

from docintel.vanilla.evaluate import _golden_checker, needed_values, retrieval_flags

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data/morgan_stanley_2025/golden_test.jsonl"


def items():
    return [json.loads(ln) for ln in open(GOLDEN, encoding="utf-8")]


def test_schema():
    its = items()
    assert len(its) >= 150 and len({it["id"] for it in its}) == len(its)
    for it in its:
        assert it["split"] == "test" and isinstance(it["verified"], bool)
        assert it["evidence"] and all(set(e) == {"page", "bbox", "kind"} for e in it["evidence"])
        if it["source"] == "derived":
            assert it["inputs"], it["id"]
        if it["source"] == "unanswerable":
            assert it["answer"] == "CANNOT_DETERMINE" and it["answer_type"] == "unanswerable"


def test_checker_next_to_golden_and_inputs():
    cg = _golden_checker(GOLDEN)
    assert "morgan_stanley" in cg.__file__
    it = next(i for i in items() if i["id"] == "ms25-k-t-borrow-growth")
    assert needed_values(it, cg) == [[288819, 348935], [it["answer"]]]
    assert cg.found(-2939, "Total Equity $ 14,504 $ 3,627 $ (2,939)")
    assert cg.found(23761, "Less: Goodwill (22,735) (23,157) (23,761)")
    assert "goldman" in _golden_checker(ROOT / "data/goldman_2025/golden.jsonl").__file__


def test_alt_pages_count_for_hit_not_all():
    f = retrieval_flags([(80, 1.0), (5, 0.5)], {27}, 3, alt_pages={80})
    assert f["hit@1"] and f["hit@k"] and not f["all@k"]
