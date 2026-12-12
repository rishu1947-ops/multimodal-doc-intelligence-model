"""Chart-to-table derendering: target schema, prompt, output parsing and table scoring.

Shared by the synthetic chart factory, the real-chart eval set and the Colab training notebook,
so train/eval use exactly the same prompt and metric.

Target schema (compact JSON, one object per chart):
    {"title": str, "unit": str, "type": str,
     "x": [category labels, as printed],
     "series": [{"name": str, "values": [number|null, ...], "axis": "right" (optional)}]}
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher

PROMPT = (
    "Extract the data table underlying this chart. Return only JSON with keys "
    '"title", "unit", "type", "x" (category labels as printed) and "series" '
    '(list of {"name", "values"}; add "axis": "right" for right-axis series). '
    "Use values exactly as printed in data labels; if a value is not printed, estimate it "
    "from the axis. Use null for missing points. Omit currency symbols and thousands separators."
)

CHART_TYPES = ["bar", "stacked_bar", "grouped_bar", "hbar", "line", "combo", "pie", "waterfall"]


def to_target_text(table: dict) -> str:
    """Canonical serialisation used as the training target."""
    return json.dumps(table, ensure_ascii=False, separators=(",", ":"))


def parse_table(text: str) -> dict | None:
    """Best-effort parse of a model's JSON output (strips code fences / chatter)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.MULTILINE).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(t[i:j + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("series"), list):
        return None
    return _untranspose(obj)


def _untranspose(obj: dict) -> dict:
    """Small VLMs often write a single-series chart as one series per category, each holding one
    scalar ({"name": "Equities", "values": 52}). That layout has only one reading, so fold it back
    into one series over x. Applied only when every series is a scalar and the names are the
    x labels (or x is missing)."""
    ser = obj["series"]
    if len(ser) < 2 or not all(isinstance(s, dict) and "name" in s for s in ser):
        return obj
    if any(isinstance(s.get("values"), (list, dict)) for s in ser):
        return obj
    x = obj.get("x") if isinstance(obj.get("x"), list) else []
    names = [str(s["name"]) for s in ser]
    if x and {_norm(n) for n in names} != {_norm(v) for v in x}:
        return obj
    return {**obj, "x": names, "series": [{"name": obj.get("title") or "value",
                                           "values": [s.get("values") for s in ser]}]}


def _vals(s) -> list:
    """A series' values as a list, whatever shape the model produced."""
    v = s.get("values") if isinstance(s, dict) else None
    if isinstance(v, dict):
        v = list(v.values())
    return v if isinstance(v, list) else []


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace(",", "").replace("$", "").replace("%", "").replace("~", "")
        neg = s.startswith("(") and s.endswith(")")
        s = s.strip("()")
        try:
            return -float(s) if neg else float(s)
        except ValueError:
            return None
    return None


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _sim(a, b) -> float:
    return SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def _match_series(gold: list[dict], pred: list[dict]) -> list[tuple[int, int]]:
    """Greedy name-similarity matching; falls back to order when names are uninformative."""
    pairs, used = [], set()
    cands = sorted(((_sim(g.get("name", ""), p.get("name", "")), gi, pi)
                    for gi, g in enumerate(gold) for pi, p in enumerate(pred)), reverse=True)
    done_g = set()
    for s, gi, pi in cands:
        if s >= 0.6 and gi not in done_g and pi not in used:
            pairs.append((gi, pi)); done_g.add(gi); used.add(pi)
    for gi in range(len(gold)):          # order fallback for the rest
        if gi in done_g:
            continue
        free = [pi for pi in range(len(pred)) if pi not in used]
        if gi < len(pred) and gi in free:
            pairs.append((gi, gi)); used.add(gi)
        elif free:
            pairs.append((gi, free[0])); used.add(free[0])
    return pairs


def _align_x(gold_x: list, pred_x: list) -> dict[int, int]:
    """Map gold x index -> pred x index by label, else by position when lengths agree."""
    m = {}
    pn = [_norm(x) for x in pred_x or []]
    for gi, gx in enumerate(gold_x):
        g = _norm(gx)
        if g in pn:
            m[gi] = pn.index(g)
    if len(m) < len(gold_x) and len(pred_x or []) == len(gold_x):
        for gi in range(len(gold_x)):
            m.setdefault(gi, gi)
    return m


def score_table(pred: dict | None, gold: dict, rel_tol: float = 0.01) -> dict:
    """Cell-level precision/recall/F1. A cell is correct if its value is within rel_tol of gold
    (abs 1e-9 for zeros). rel_tol: 0.01 for printed labels, 0.05 for visual estimates."""
    n_gold = sum(sum(v is not None for v in s["values"]) for s in gold["series"])
    if pred is None:
        return {"valid": False, "correct": 0, "n_gold": n_gold, "n_pred": 0,
                "precision": 0.0, "recall": 0.0, "f1": 0.0, "x_acc": 0.0}
    pser = [s for s in pred.get("series") or [] if isinstance(s, dict)]
    n_pred = sum(sum(_num(v) is not None for v in _vals(s)) for s in pser)
    px = pred.get("x") if isinstance(pred.get("x"), list) else []
    xmap = _align_x(gold["x"], px)
    correct = 0
    for gi, pi in _match_series(gold["series"], pser):
        gv, pv = gold["series"][gi]["values"], _vals(pser[pi])
        for xi, g in enumerate(gv):
            if g is None or xi not in xmap or xmap[xi] >= len(pv):
                continue
            p = _num(pv[xmap[xi]])
            if p is None:
                continue
            if abs(p - g) <= max(abs(g) * rel_tol, 1e-9):
                correct += 1
    prec = correct / n_pred if n_pred else 0.0
    rec = correct / n_gold if n_gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    x_acc = sum(_norm(gx) in {_norm(p) for p in px} for gx in gold["x"]) / max(len(gold["x"]), 1)
    return {"valid": True, "correct": correct, "n_gold": n_gold, "n_pred": n_pred,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "x_acc": round(x_acc, 4)}


def aggregate(scores: list[dict]) -> dict:
    n = len(scores)
    if not n:
        return {}
    c = sum(s["correct"] for s in scores)
    ng = sum(s["n_gold"] for s in scores)
    npred = sum(s["n_pred"] for s in scores)
    p, r = (c / npred if npred else 0.0), (c / ng if ng else 0.0)
    return {"n_charts": n,
            "json_valid": round(sum(s["valid"] for s in scores) / n, 4),
            "cell_precision": round(p, 4), "cell_recall": round(r, 4),
            "cell_f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
            "mean_chart_f1": round(sum(s["f1"] for s in scores) / n, 4),
            "perfect_charts": round(sum(s["f1"] == 1.0 for s in scores) / n, 4),
            "x_acc": round(sum(s["x_acc"] for s in scores) / n, 4)}
