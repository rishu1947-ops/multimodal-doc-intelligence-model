"""Structured evidence + calculator for question answering (report sections 3.2 and 3.4).

Instead of asking the VLM to read pixels and do arithmetic in its head:
  - charts become data tables (vector parse, raster line measurement, else the plain VLM
    derenderer; chart_pipeline)
  - tables become rows of cells rebuilt from the PDF's own words
  - text regions are given as the exact PDF text
  - the model writes any arithmetic as `CALC: <expression>`; Python evaluates it

`build_context` produces the evidence text; `apply_calculator` turns a model reply into the
final answer line that scoring.score reads.
"""
from __future__ import annotations

import ast
import copy
import math
import operator
import re
from functools import lru_cache
from pathlib import Path

import fitz

from . import ingest
from .chart_pipeline import derender

PAD = ingest.CROP_PAD


# ---------------------------------------------------------------- tables
def region_rows(pdf: str | Path, page: int, bbox: list[float], pad: float = PAD) -> list[list[str]]:
    """Words in a region grouped into visual rows (by vertical centre), each row split into cells
    at wide horizontal gaps. A lone '$' is joined to the number after it."""
    return page_rows(ingest.open_doc(str(pdf))[page - 1], bbox, pad)


def page_rows(p: fitz.Page, bbox: list[float], pad: float = PAD) -> list[list[str]]:
    """region_rows on an open page."""
    r = (fitz.Rect(bbox) + (-pad, -pad, pad, pad)) & p.rect
    words = [w for w in p.get_text("words", clip=r) if w[4].strip()]
    if not words:
        return []
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows: list[list] = []
    for w in words:
        cy = (w[1] + w[3]) / 2
        h = w[3] - w[1]
        if rows and abs(cy - rows[-1][0]) <= 0.45 * h:
            rows[-1][1].append(w)
        else:
            rows.append([cy, [w]])
    out = []
    for _, ws in rows:
        ws.sort(key=lambda w: w[0])
        cells, cur, last_x1 = [], [], None
        for w in ws:
            gap = w[0] - last_x1 if last_x1 is not None else 0
            h = w[3] - w[1]
            # table cells sit far apart; words inside a label ('S&P 500 Financials') are one space apart
            if cur and cur[-1] != "$" and (gap > 0.6 * h or (w[4] == "$" and gap > 0.3 * h)):
                cells.append(" ".join(cur))
                cur = []
            cur.append(w[4])
            last_x1 = w[2]
        if cur:
            cells.append(" ".join(cur))
        cells = [re.sub(r"^\$ (?=[\d(])", "$", c) for c in cells]
        out.append(cells)
    return out


def merge_headers(rows: list[list[str]]) -> list[list[str]]:
    """Two-level headers ('2025 | 2024' over 'High | Low | High | Low') -> '2025 High | 2025 Low | ...'."""
    out, i = [], 0
    year = re.compile(r"^(19|20)\d\d$")
    while i < len(rows):
        a = rows[i]
        b = rows[i + 1] if i + 1 < len(rows) else None
        if b and len(a) >= 2 and all(year.match(c) for c in a):
            for n_lead in (0, 1):   # b may start with a row-label cell such as '$ in millions'
                lead, labels = b[:n_lead], b[n_lead:]
                if (len(labels) > len(a) and len(labels) % len(a) == 0
                        and not any(re.search(r"\d", c) for c in labels)):
                    k = len(labels) // len(a)
                    out.append(lead + [f"{a[j // k]} {lab}" for j, lab in enumerate(labels)])
                    i += 2
                    break
            else:
                out.append(a)
                i += 1
            continue
        out.append(a)
        i += 1
    return out


def rows_to_text(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(r) for r in rows)


_NUM_CELL = re.compile(r"^-?\$?\(?-?\$?[\d,]*\.?\d+\)?\s?%?$")


def normalize_negative(cell: str) -> str:
    """Accounting negatives -> a leading minus: '(1,113)' -> '-1,113', '$(997)' -> '-$997',
    '(17.4) %' -> '-17.4%'. Other cells are returned unchanged."""
    c = cell.strip()
    m = re.fullmatch(r"(\$?)\((\$?)([\d,]*\.?\d+)\)\s?(%?)", c)
    if not m:
        return cell
    return f"-{m[1] or m[2]}{m[3]}{m[4]}"


_STOP = set("""a an and the of in on for to from by as at is was were be what which how much many did
does do using per table statement statements consolidated results its their this that than with
million millions billion billions dollar dollars percentage percent share year years combined total
change changed between over during s""".split())


def _words(s: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]+", s.lower()) if w not in _STOP and len(w) > 2}


def structure_table(rows: list[list[str]], question: str | None = None, max_rows: int = 20,
                    focus: bool = False) -> str:
    """Rows -> text where every value names its column and every row its section:
    'Platform Solutions / Provision for credit losses | 2025: -1,380 | 2024: 1,544 | 2023: 1,137'.
    A 2B model reading '| (1,380) | 1,544 |' tends to pick the wrong column and drop the sign.

    Long tables (> max_rows data rows) are cut to the rows whose label shares a word with the
    question, so the model doesn't copy the whole table back; if nothing matches, all rows are kept.

    focus=True is for looking up one quantity ('Global Banking & Markets net revenues'): only the
    rows sharing the most words with it (or one fewer) are kept, whatever the table's length, so
    'Total / Net revenues' is not offered next to the segment row."""
    header: list[str] | None = None
    section = ""
    data: list[tuple[str, list[str]]] = []
    year = re.compile(r"^(19|20)\d\d\b")
    for r in rows:
        years = [c for c in r if year.match(c)]
        if len(years) >= 2 and years == r[len(r) - len(years):]:   # '... | 2025 | 2024 | 2023'
            header = years
            continue
        nums = [c for c in r if _NUM_CELL.match(c.replace(" ", ""))]
        if not nums:
            if (len(r) == 1 and len(r[0]) < 60 and header is not None
                    and not re.search(r"year ended|in millions|in billions|\.$", r[0], re.I)):
                section = r[0]
            continue
        label = " ".join(c for c in r if c not in nums) or "(row)"
        vals = [normalize_negative(c) for c in r if c in nums]
        data.append((f"{section} / {label}" if section else label, vals))
        # 'Total operating expenses' closes the 'Operating expenses' block; a segment block
        # ('Platform Solutions') is not closed by its own 'Total operating expenses' line
        if section and label.lower().startswith("total") and _words(section) <= _words(label):
            section = ""

    if header is None or not data:          # not a recognisable year table: keep the plain rows
        return rows_to_text([[normalize_negative(c) for c in r] for r in rows])

    note = ""
    if question and (focus or len(data) > max_rows):
        q = _words(question)
        overlap = [len(_words(d[0]) & q) for d in data]
        floor = max(1, max(overlap) - 1) if focus else 1
        keep = [d for d, n in zip(data, overlap) if n >= floor]
        if keep and len(keep) < len(data):
            note = f"\n({len(data) - len(keep)} other rows of this table omitted as not relevant)"
            data = keep
    lines = []
    for label, vals in data:
        if len(vals) == len(header):
            cells = [f"{h}: {v}" for h, v in zip(header, vals)]
        else:                                   # misaligned row: don't guess the columns
            cells = vals
        lines.append(" | ".join([label] + cells))
    return "\n".join(lines) + note


# ---------------------------------------------------------------- charts
def table_to_text(t: dict) -> str:
    """Derender schema -> a compact markdown table (one row per category)."""
    unit = f" ({t['unit']})" if t.get("unit") else ""
    series = [s for s in t.get("series") or [] if isinstance(s, dict)]
    notes = t.get("_notes") or {}
    if notes.get("totals"):
        series = series + [{"name": "Total (printed above bar)", "values": notes["totals"]}]
    for r in notes.get("rows", []):
        series = series + [{"name": r["label"] or "printed row", "values": r["values"]}]
    head = ["category"] + [str(s.get("name", f"series {i + 1}")) for i, s in enumerate(series)]
    lines = [f"Chart: {t.get('title', '')}{unit}, type {t.get('type', '?')}",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, x in enumerate(t.get("x") or []):
        cells = []
        for s in series:
            v = s.get("values")
            v = v[i] if isinstance(v, list) and i < len(v) else None
            cells.append("–" if v is None else str(v))
        lines.append(f"| {x} | " + " | ".join(cells) + " |")
    if notes.get("other"):
        lines.append("Other printed annotations: " + "; ".join(notes["other"]))
    return "\n".join(lines)


@lru_cache(maxsize=64)
def _chart_result(pdf: str, page: int, bbox: tuple, vlm_key: int) -> tuple[dict | None, str]:
    res = derender(pdf, page, list(bbox), _VLM.get(vlm_key), None, ("vector", "raster", "plain"))
    return res["table"], res["method"] or "none"


_VLM: dict[int, object] = {}


def chart_data(pdf: str | Path, page: int, bbox: list[float], vlm=None) -> tuple[dict | None, str]:
    """(derendered table, method). method: vector (exact, from the PDF) or plain (VLM estimate).
    The table is a deep copy, so callers may rescale it."""
    _VLM[id(vlm)] = vlm
    t, m = _chart_result(str(pdf), page, tuple(bbox), id(vlm))
    return copy.deepcopy(t), m


def chart_table(pdf: str | Path, page: int, bbox: list[float], vlm=None) -> tuple[str, str]:
    """(table text, method)."""
    t, m = chart_data(pdf, page, bbox, vlm)
    return (table_to_text(t) if t else ""), m


# ---------------------------------------------------------------- units
def money_unit(s: str | None) -> str | None:
    """'$bn', '($ in billions)', 'in millions, except per share amounts' -> 'bn' / 'mn' / None."""
    s = (s or "").lower()
    if re.search(r"\bbn\b|billion", s):
        return "bn"
    if re.search(r"\bmn\b|\bmm\b|million", s):
        return "mn"
    return None


def table_unit(rows: list[list[str]]) -> str | None:
    for r in rows[:6]:                       # the unit sits in the header ('$ in millions')
        for c in r:
            if re.search(r"in (millions|billions)", c, re.I):
                return money_unit(c)
    return None


def scale_chart(t: dict, factor: float, unit_label: str) -> dict:
    """Multiply every number of a derendered chart (series, printed totals) by factor.
    Text cells such as '27%' and series named as percentages are left alone."""
    def sc(vals):
        if not isinstance(vals, list):
            return vals
        out = []
        for v in vals:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                x = round(v * factor, 6)
                v = f"{x:,.0f}" if x == int(x) else f"{x:,}"
            out.append(v)
        return out
    for s in t.get("series") or []:
        if isinstance(s, dict) and "%" not in str(s.get("name", "")):
            s["values"] = sc(s.get("values"))
    notes = t.get("_notes") or {}
    if notes.get("totals"):
        notes["totals"] = sc(notes["totals"])
    t["unit"] = unit_label
    return t


# ---------------------------------------------------------------- text facts
_MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(billion|million|bn|mn)?", re.I)
_CHANGE = re.compile(r"(\d+(?:\.\d+)?)\s?%\s+(higher|lower|up|down)\s+(?:than|from|compared with)\s+((?:19|20)\d\d)", re.I)


def text_facts(text: str, factor: float = 1.0) -> list[str]:
    """Plain statements in narrative text -> labelled facts, e.g.
    'Net revenues in FICC were $14.52 billion, 9% higher than 2024' ->
       'Net revenues in FICC (2025, the year compared with 2024): $14.52 billion'
       'Net revenues in FICC: change vs 2024 = +9% (a growth rate, not the value)'.
    A 2B model otherwise tends to apply the growth rate to the value it was asked for."""
    facts = []
    for sent in re.split(r"(?<=[.;])\s+", text):
        m = re.search(r"^(.{3,80}?)\s+(?:were|was|totaled|totalled|of)\s+\$", sent)
        if not m:
            continue
        subject = m.group(1).strip(" ,")
        money = _MONEY.search(sent, m.end() - 1)
        if not money:
            continue
        ch = _CHANGE.search(sent)
        year = f" ({int(ch.group(3)) + 1}, the year compared with {ch.group(3)})" if ch else ""
        num = float(money.group(1).replace(",", ""))
        unit = money_unit(money.group(2)) or ""
        if factor != 1.0 and unit == "bn":
            val = f"${num * factor:,.0f} million (= ${money.group(1)} billion)"
        else:
            val = money.group(0).strip()
        facts.append(f"- {subject}{year}: {val}")
        if ch:
            sign = "+" if ch.group(2).lower() in ("higher", "up") else "-"
            facts.append(f"- {subject}: change vs {ch.group(3)} = {sign}{ch.group(1)}% "
                         "(a growth rate, not the value)")
    return facts


def _region_text(pdf, page: int, bbox) -> str:
    p = ingest.open_doc(str(pdf))[page - 1]
    r = (fitz.Rect(bbox) + (-PAD, -PAD, PAD, PAD)) & p.rect
    return " ".join(p.get_text("text", clip=r).split())


def build_context(item: dict, pdf: str | Path, vlm=None, only: list[int] | None = None,
                  question: str | None = None) -> tuple[str, list[str]]:
    """Evidence text for every region of an item, plus the method used per region.

    When the evidence mixes $ billions (charts, narrative text) with a table in $ millions, the
    billions are converted to millions and every block says which unit it is in: the model would
    otherwise divide 14.89 ($bn) by 16,679 ($mn).

    only: emit just these evidence indices (0-based), for looking up one part of a question; the
    unit decision is still made over all the evidence, so the parts agree. question: a narrower
    text to cut tables to (then only the best-matching rows are kept, see structure_table)."""
    ev = item["evidence"]
    charts = {i: chart_data(pdf, e["page"], e["bbox"], vlm) for i, e in enumerate(ev) if e.get("kind") == "chart"}
    tables = {i: merge_headers(region_rows(pdf, e["page"], e["bbox"]))
              for i, e in enumerate(ev) if e.get("kind") == "table"}
    texts = {i: _region_text(pdf, e["page"], e["bbox"]) for i, e in enumerate(ev)
             if e.get("kind", "text") not in ("chart", "table")}
    t_units = {i: table_unit(r) for i, r in tables.items()}
    to_mn = "mn" in t_units.values() and (
        any(t and money_unit(t.get("unit")) == "bn" for t, _ in charts.values())
        or any(re.search(r"\$\s?[\d.,]+\s*billion", x, re.I) for x in texts.values()))
    factor = 1000.0 if to_mn else 1.0

    parts, methods = [], []
    if to_mn:
        parts.append("NOTE: all dollar amounts below are in $ millions; values printed in $ billions "
                     "were multiplied by 1,000.")
    for i, e in enumerate(ev):
        if only is not None and i not in only:
            continue
        kind = e.get("kind", "text")
        head = f"[Evidence {i + 1}: page {e['page']}, {kind}]"
        if kind == "chart":
            t, m = charts[i]
            methods.append(f"chart:{m}")
            note = {"vector": "exact values read from the PDF",
                    "raster": "values MEASURED from the chart image: line positions calibrated to "
                              "the printed axis labels, accurate to about 1% of the axis range"
                    }.get(m, "values ESTIMATED from the chart image; may be off by a few %")
            if t and to_mn and money_unit(t.get("unit")) == "bn":
                t = scale_chart(t, factor, "$ millions, converted from $bn")
            if t:
                parts.append(f"{head} data table extracted from the chart ({note}):\n{table_to_text(t)}")
            else:
                parts.append(f"{head} (no data could be extracted; use the image)")
            if m not in ("vector", "raster"):   # whatever text the PDF has near the chart
                extra = rows_to_text(region_rows(pdf, e["page"], e["bbox"]))
                if extra:
                    parts.append(f"[Evidence {i + 1}: text printed in the chart region]\n{extra}")
        elif kind == "table":
            methods.append("table:rows")
            u = {"mn": " Dollar amounts are in $ millions.", "bn": " Dollar amounts are in $ billions."}
            parts.append(f"{head} rows rebuilt from the PDF text (negative values have a minus sign)."
                         f"{u.get(t_units[i], '')}\n"
                         f"{structure_table(tables[i], question or item.get('question'), focus=question is not None)}")
        else:
            methods.append("text:native")
            facts = text_facts(texts[i], factor)
            block = f"{head} exact text:\n{texts[i]}"
            if facts:
                block += "\nFacts stated in this text:\n" + "\n".join(facts)
            parts.append(block)
    return "\n\n".join(parts), methods


# ---------------------------------------------------------------- calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt, "sum": lambda *a: sum(a)}


def _cagr(start, end, years):
    if years <= 0 or start <= 0 or end < 0:
        raise ValueError("cagr needs start > 0, end >= 0, years > 0")
    return ((end / start) ** (1 / years) - 1) * 100


# Named financial formulas. The model picks the operation and names the operands; the formula and
# its scale are fixed here, so a points change can't come out as a % change, a share is always a
# percent (never a fraction), and nothing is multiplied by 1,000 or by 100 twice. Keyword arguments
# make the operand order explicit: share(part=..., total=...) can't be inverted by accident.
FORMULAS = {
    "change": lambda new, old: new - old,                         # in the unit of the inputs
    "pct_change": lambda new, old: (new - old) / abs(old) * 100,  # % growth or decline
    "points_change": lambda new, old: new - old,                  # change of a percentage, in points
    "share": lambda part, total: part / total * 100,              # part as a % of total
    "margin": lambda earnings, revenue: earnings / revenue * 100,
    "ratio": lambda a, b: a / b,
    "cagr": _cagr,                                                # in %
    "difference": lambda a, b: a - b,                             # A excluding B
    "total": lambda *values: sum(values),
}
FORMULA_DOCS = {
    "change": "new minus old, in the unit of the numbers",
    "pct_change": "percentage growth or decline from old to new",
    "points_change": "change of a percentage (e.g. ROE), in percentage points",
    "share": "part as a percentage of total",
    "margin": "earnings as a percentage of revenue",
    "ratio": "a divided by b",
    "cagr": "compound annual growth rate, in %",
    "difference": "a minus b (A excluding B)",
    "total": "a plus b plus ...",
}
_USES_FORMULA = re.compile(r"\b(" + "|".join(FORMULAS) + r")\s*\(")


def safe_eval(expr: str) -> float:
    """Evaluate plain arithmetic (numbers, + - * / **, parentheses, round/abs/min/max/sqrt/sum) and
    the named formulas in FORMULAS, which take positional or keyword arguments."""
    expr = expr.strip().strip("`").replace("−", "-").replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)          # 1,234 -> 1234
    expr = re.sub(r"\$\s?", "", expr)
    if _USES_FORMULA.search(expr):
        # the formulas take numbers as printed: points_change(new=15.0%, old=7.5%) is 7.5 points
        expr = re.sub(r"(\d+(?:\.\d+)?)\s?%", r"\1", expr)
    else:
        expr = re.sub(r"(\d+(?:\.\d+)?)\s?%", r"(\1/100)", expr)  # 12% -> (12/100)

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FORMULAS
                and all(k.arg for k in n.keywords)):           # no **kwargs
            # an unknown or missing argument name raises TypeError: the CALC is not used
            return FORMULAS[n.func.id](*[ev(a) for a in n.args], **{k.arg: ev(k.value) for k in n.keywords})
        raise ValueError(f"not allowed: {ast.dump(n)[:60]}")
    return float(ev(ast.parse(expr, mode="eval")))


_ARITH = re.compile(r"\d\s*[-+*/^×÷]\s*[\d(]|[a-z]\(")
# '**CALC:** x', '**ANSWER**: x', '*SOURCE:* x': Markdown emphasis around the line labels (bigger
# models write Markdown). Only the label is touched: '**' inside an expression is a power.
_MD_LABEL = re.compile(r"\*{1,2}(CALC|ANSWER|SOURCE)\*{0,2}\s*([:：])\s*\*{0,2}\s*", re.IGNORECASE)


def normalize_labels(text: str) -> str:
    return _MD_LABEL.sub(lambda m: f"{m.group(1).upper()}: ", text)


def apply_calculator(text: str, lookup: bool = False) -> tuple[str, dict]:
    """If the reply has a CALC line, evaluate it and append 'ANSWER: <result>' (the scorer reads the
    last ANSWER line). An explicit CANNOT_DETERMINE answer is kept.

    The FIRST CALC line that contains arithmetic and evaluates is used: a 2B model sometimes follows
    a correct CALC with a loop of junk lines ('CALC: 181.567' x 20, problems log 3.8).
    lookup=True (the question asks for a value, not a calculation; answer_check.needs_calculation):
    a CALC is ignored unless the model's ANSWER defers to it ('ANSWER: CALC').
    A bare number ('CALC: -1380') is a looked-up value, not arithmetic: it is used only when no CALC
    line has arithmetic and the ANSWER defers to it ('CALC: -1380' then 'ANSWER: CALC').
    Markdown emphasis around the CALC / ANSWER / SOURCE labels is removed first (normalize_labels)."""
    text = normalize_labels(text)
    calls = re.findall(r"\bCALC\s*[:：]\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    info: dict = {"calc": None, "calc_result": None, "calc_error": None}
    final = re.findall(r"ANSWER\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    if not calls or (final and "CANNOT" in final[-1].upper()):
        return text, info
    exprs = [re.split(r";|\bANSWER\b", c, flags=re.IGNORECASE)[0].strip() for c in calls]
    info["calc"] = exprs[0]
    if lookup and final and final[-1].strip().upper() != "CALC":
        info["calc_error"] = "lookup question: CALC ignored"
        return text, info
    errors = []
    for e in exprs:
        # a bare number ('CALC: 3.35', 'CALC: (68)') is a lookup, not arithmetic: keep the model's ANSWER
        if not _ARITH.search(e):
            errors.append("no arithmetic")
            continue
        try:
            v = safe_eval(e)
        except Exception as ex:  # noqa: BLE001  try the next line, else keep the model's own answer
            errors.append(repr(ex))
            continue
        info.update(calc=e, calc_result=v)
        return f"{text}\nANSWER: {round(v, 4)}", info
    if final and final[-1].strip().upper() == "CALC":       # the answer is the CALC line's own value
        for e in exprs:
            try:
                v = safe_eval(e)
            except Exception:  # noqa: BLE001
                continue
            info.update(calc=e, calc_result=v)
            return f"{text}\nANSWER: {round(v, 4)}", info
    info["calc_error"] = errors[0]
    return text, info
