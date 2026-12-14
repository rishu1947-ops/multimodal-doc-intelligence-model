import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from docintel.decompose import answer, evidence_for, parse_values, split_question
from docintel.qa_tools import apply_calculator, structure_table
from docintel.scoring import score

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "annual-report.pdf"


def test_split_question():
    q = ("Using FICC and Equities net revenues for 2025 from the text and total financing net revenues "
         "for 2025 from the financing chart, what percentage of combined FICC and Equities net revenues "
         "came from financing?")
    parts, ask = split_question(q)
    assert parts == [("FICC and Equities net revenues for 2025", "text"),
                     ("total financing net revenues for 2025", "financing chart")]
    assert ask.startswith("what percentage of combined")
    parts, _ = split_question("Using total durable revenues for 2025 from the 'More Durable Revenues Across "
                              "AWM' chart and Asset & Wealth Management net revenues for 2025 from the "
                              "segment table, what percentage of AWM net revenues were durable revenues?")
    assert [s for _, s in parts] == ["More Durable Revenues Across AWM chart", "segment table"]
    # one source, or no 'Using' clause: not decomposed
    assert split_question("Using the segment operating results table, by what percentage did GBM grow?") is None
    assert split_question("Using the 'Firmwide Net Revenues' chart, by what percentage did net revenues "
                          "grow from 2019 ($36.55bn) to 2025?") is None
    assert split_question("What was net revenues in 2025?") is None


def test_evidence_for_maps_sources_to_kinds():
    ev = [{"kind": "chart"}, {"kind": "text"}, {"kind": "text"}]
    assert evidence_for([("a", "text"), ("b", "financing chart")], ev) == [[1, 2], [0]]
    assert evidence_for([("a", "segment table"), ("b", "chart")], ev) is None    # no table evidence


def test_parse_values():
    out = parse_values("VALUE: Net revenues in FICC 2025 = $14.52\n- VALUE: Equities 2025 = 16.54 billion\n"
                       "VALUE: GBM net revenues = $41,453\nVALUE: x = (1,380)")
    assert out == [("Net revenues in FICC 2025", "$14.52"), ("Equities 2025", "16.54"),
                   ("GBM net revenues", "$41,453"), ("x", "-1,380")]
    assert parse_values("ANSWER: 5") == []


def test_structure_table_focus_keeps_best_rows():
    rows = [["$ in millions", "2025", "2024"], ["Global Banking & Markets"], ["Net revenues", "41,453", "35,067"],
            ["Net earnings", "13,117", "10,684"], ["Provision for credit losses", "378", "84"],
            ["Asset & Wealth Management"], ["Net revenues", "16,679", "16,316"],
            ["Total"], ["Net revenues", "58,283", "53,512"]]
    out = structure_table(rows, "Global Banking & Markets net revenues for 2025", focus=True)
    lines = out.splitlines()
    assert lines[0] == "Global Banking & Markets / Net revenues | 2025: 41,453 | 2024: 35,067"
    assert "Total / Net revenues" not in out and "Asset & Wealth" not in out and "omitted" in lines[-1]
    # without focus a short table is kept whole
    assert "Total / Net revenues" in structure_table(rows, "Global Banking & Markets net revenues for 2025")


class ScriptedVLM:
    """Returns canned replies in order and records the prompts."""
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def ask(self, prompt, images=None, system=None):
        self.prompts.append((prompt, len(images or [])))
        return SimpleNamespace(text=self.replies.pop(0), latency_s=1.0,
                               usage={"prompt_tokens": 10, "completion_tokens": 5})


@pytest.mark.skipif(not PDF.exists(), reason="annual report not present")
def test_answer_looks_up_each_part_then_combines():
    gold = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/goldman_2025/golden.jsonl",
            encoding="utf-8") if l.strip() and not l.startswith("//")}
    item = gold["gs25-m-fin-of-gbm-2025"]
    vlm = ScriptedVLM(["VALUE: total financing net revenues 2025 = 11,450",
                       "VALUE: Global Banking & Markets net revenues 2025 = $41,453",
                       "CALC: 11450 / 41453 * 100\nANSWER: CALC"])
    res = answer(item, PDF, vlm, with_images=True, final_prompt=lambda c: f"Evidence:\n{c}\n\nQ", system="s")
    (p_chart, n1), (p_table, n2), (p_final, n3) = vlm.prompts
    assert "11,450" in p_chart and "Global Banking" not in p_chart and n1 == 1      # chart part: chart only
    assert "$41,453" in p_table and "58,283" not in p_table and n2 == 1            # segment row, not the total
    assert n3 == 0 and "$ millions" in p_final and "- Global Banking & Markets net revenues for 2025 = $41,453" in p_final and "Evidence 1" not in p_final
    assert res["latency_s"] == 3.0 and res["usage"]["prompt_tokens"] == 30 and res["n_images"] == 2
    text, _ = apply_calculator(res["text"])
    assert score(text, item).correct

    vlm = ScriptedVLM(["I could not find it."])                         # a lookup fails: caller falls back
    res = answer(item, PDF, vlm, with_images=False, final_prompt=str, system="s")
    assert res["fallback"] and len(vlm.prompts) == 1 and vlm.prompts[0][1] == 0

    assert answer(gold["gs25-t-seg-gbm-growth"], PDF, vlm, True, str, "s") is None  # one source


def test_parse_values_without_value_prefix():
    """Replies the 2B model actually gave (12/14 run) instead of the VALUE form."""
    assert parse_values("FICC: 2025 = $14.52 billion  \nEquities: 2025 = $16.54 billion") == [
        ("FICC: 2025", "$14.52"), ("Equities: 2025", "$16.54")]
    assert parse_values("Net revenues in Equities (2025, the year compared with 2024): $16.54 billion\n"
                        "Net revenues in Equities: change vs 2024 = +23% (a growth rate, not the value)") == [
        ("Net revenues in Equities (2025, the year compared with 2024)", "$16.54")]   # growth line skipped
    assert parse_values("Global Banking & Markets / Net revenues | 2025: $41,453 = 41,453")[0][1] == "41,453"
    assert parse_values("Asset & Wealth Management / Net revenues 2025: $16,679")[0][1] == "$16,679"
    assert parse_values("Margin: 12.5%") == [("Margin", "12.5%")]
    assert parse_values("I could not find it.") == []
