"""Rule-based answer scoring with unit normalisation and numeric tolerance.

Per the architecture report (section 6): no BLEU/BERTScore. "1 billion" == "1,000 million",
printed values are scored exactly (at the gold's printed precision) and
estimates are scored within a relative tolerance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Multipliers relative to 1 unit of currency/count.
SCALE_WORDS = {
    "trillion": 1e12, "tn": 1e12, "t": 1e12,
    "billion": 1e9, "bn": 1e9, "b": 1e9, "bil": 1e9,
    "million": 1e6, "mn": 1e6, "m": 1e6, "mm": 1e6, "mil": 1e6,
    "thousand": 1e3, "k": 1e3,
}
# Gold "unit" field -> multiplier of the gold's display scale.
UNIT_SCALE = {
    "usd": 1.0, "usd_k": 1e3, "usd_mn": 1e6, "usd_bn": 1e9, "usd_tn": 1e12,
    "count": 1.0, "pct": 1.0, "bps": 1.0, "ratio": 1.0, "index": 1.0,
}

CANNOT = "CANNOT_DETERMINE"

_NUM_RE = re.compile(
    r"(?P<neg>\(|-|−|–)?\s*\$?\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*\)?"
    r"\s*(?P<suffix>%|percent|bps|basis points|trillion|billion|million|thousand|tn|bn|bil|mn|mm|mil|[tbmk]\b)?",
    re.IGNORECASE,
)


@dataclass
class NumberMention:
    value: float           # numeric value as written
    scale: float | None    # multiplier implied by a scale word, None if absent
    is_pct: bool
    is_bps: bool


def extract_final_answer(text: str) -> str:
    """Return the text after the last 'ANSWER:' marker, else the last non-empty line."""
    m = list(re.finditer(r"ANSWER\s*[:：]\s*(.+)", text, flags=re.IGNORECASE))
    if m:
        return m[-1].group(1).strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def parse_numbers(text: str) -> list[NumberMention]:
    out = []
    for m in _NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        val = float(raw)
        neg = m.group("neg")
        if neg and (neg != "(" or m.group(0).rstrip().endswith(")")):
            val = -val
        suf = (m.group("suffix") or "").lower()
        is_pct = suf in ("%", "percent")
        is_bps = suf in ("bps", "basis points")
        scale = SCALE_WORDS.get(suf) if suf and not (is_pct or is_bps) else None
        out.append(NumberMention(val, scale, is_pct, is_bps))
    return out


def _to_gold_units(n: NumberMention, gold_unit: str) -> float:
    """Express a predicted number in the gold's display unit (e.g. usd_bn)."""
    gold_mult = UNIT_SCALE.get(gold_unit, 1.0)
    if gold_unit.startswith("usd") and n.scale is not None:
        return n.value * n.scale / gold_mult
    return n.value  # no scale word: assume the model answered in the asked unit


def _decimals(x: float) -> int:
    s = repr(float(x))
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


def numeric_match(pred: float, gold: float, tol_type: str, tol: float) -> bool:
    if tol_type == "exact":
        # Exact at the gold's printed precision (e.g. 36.55 accepts 36.548..36.552).
        half_ulp = 0.5 * 10 ** (-_decimals(gold))
        return abs(pred - gold) <= half_ulp + 1e-9
    if tol_type == "rel":
        if gold == 0:
            return abs(pred) <= tol
        return abs(pred - gold) / abs(gold) <= tol
    if tol_type == "abs":
        return abs(pred - gold) <= tol
    raise ValueError(f"unknown tolerance type {tol_type}")


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9%.]+", " ", s.lower()).strip()


@dataclass
class Score:
    correct: bool
    abstained: bool
    parsed: str | float | None
    reason: str


def score(prediction: str, gold: dict) -> Score:
    """Score one raw model output against one golden item."""
    final = extract_final_answer(prediction)
    abstained = CANNOT.lower() in final.lower() or "cannot determine" in final.lower()
    if gold.get("answer_type") == "unanswerable":
        return Score(abstained, abstained, final, "abstention expected")
    if abstained:
        return Score(False, True, final, "abstained")

    if gold["answer_type"] == "numeric":
        nums = parse_numbers(final) or parse_numbers(prediction)[-1:]
        if not nums:
            return Score(False, False, None, "no number found")
        tol = gold.get("tolerance", {"type": "exact"})
        unit = gold.get("unit", "count")
        # The model may restate several numbers ("rose from 9.40 to 14.89 = 58%");
        # take the last mention, which is the conclusion by convention.
        n = nums[-1]
        val = _to_gold_units(n, unit)
        ok = numeric_match(val, float(gold["answer"]), tol["type"], tol.get("value", 0.0))
        return Score(ok, False, val, "numeric")

    # Text / categorical answers: any accepted alias must appear in the final answer.
    aliases = [gold["answer"]] + gold.get("aliases", [])
    nf = _norm_text(final)
    ok = any(_norm_text(a) and re.search(rf"\b{re.escape(_norm_text(a))}\b", nf) for a in aliases)
    return Score(bool(ok), False, final, "text")
