import copy
import random

from docintel.chartgen import make_chart
from docintel.derender import parse_table, score_table, to_target_text

GOLD = {"title": "Financing", "unit": "$bn", "type": "stacked_bar", "x": ["2021", "2022"],
        "series": [{"name": "FICC financing", "values": [2.01, 2.87]},
                   {"name": "Equities financing", "values": [4.02, None]}]}


def test_perfect_and_parse_with_fences():
    out = "Sure:\n```json\n" + to_target_text(GOLD) + "\n```"
    s = score_table(parse_table(out), GOLD)
    assert s["f1"] == 1.0 and s["n_gold"] == 3


def test_series_matched_by_name_not_order():
    pred = copy.deepcopy(GOLD)
    pred["series"].reverse()
    assert score_table(pred, GOLD)["f1"] == 1.0


def test_swapped_values_legend_confusion_is_wrong():
    pred = copy.deepcopy(GOLD)
    pred["series"][0]["values"], pred["series"][1]["values"] = [4.02, None], [2.01, 2.87]
    assert score_table(pred, GOLD)["correct"] == 0


def test_string_values_and_tolerance():
    pred = copy.deepcopy(GOLD)
    pred["series"][0]["values"] = ["$2.01", "2.95"]   # 2.95 vs 2.87 = 2.8% off
    assert score_table(pred, GOLD, rel_tol=0.01)["correct"] == 2
    assert score_table(pred, GOLD, rel_tol=0.05)["correct"] == 3


def test_x_alignment_by_label():
    pred = copy.deepcopy(GOLD)
    pred["x"] = ["2020", "2021", "2022"]
    pred["series"][0]["values"] = [1.5, 2.01, 2.87]
    pred["series"][1]["values"] = [3.0, 4.02, None]
    s = score_table(pred, GOLD)
    assert s["recall"] == 1.0 and s["precision"] < 1.0


def test_invalid_output():
    assert parse_table("no json here") is None
    assert score_table(None, GOLD)["f1"] == 0.0


def test_generator_targets_are_self_consistent():
    for i in range(60):
        fig, tab, meta = make_chart(random.Random(i))
        assert len(tab["x"]) == len(tab["series"][0]["values"])
        assert score_table(parse_table(to_target_text(tab)), tab)["f1"] == 1.0
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_malformed_model_output_never_crashes():
    for bad in [{"series": [{"name": "a", "values": 3.5}]}, {"series": [{"values": {"2021": 2.01}}], "x": "2021"},
                {"series": None}, {"series": ["oops", {"name": "FICC financing", "values": "2.01"}]}]:
        score_table(bad, GOLD)
    s = score_table({"x": ["2021", "2022"], "series": [{"name": "FICC financing", "values": {"a": 2.01, "b": 2.87}}]}, GOLD)
    assert s["correct"] == 2
