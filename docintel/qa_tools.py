"""Structured evidence + calculator for question answering (report sections 3.2 and 3.4).

Instead of asking the VLM to read pixels and do arithmetic in its head:
  - charts become data tables (vector parse, else the plain VLM derenderer, chart_pipeline)
  - tables become rows of cells rebuilt from the PDF's own words
  - text regions are given as the exact PDF text
  - the model writes any arithmetic as `CALC: <expression>`; Python evaluates it

`build_context` produces the evidence text; `apply_calculator` turns a model reply into the
final answer line that scoring.score reads.
"""
from __future__ import annotations

import ast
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
    p = ingest.open_doc(str(pdf))[page - 1]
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


def structure_table(rows: list[list[str]], question: str | None = None, max_rows: int = 20) -> str:
    """Rows -> text where every value names its column and every row its section:
    'Platform Solutions / Provision for credit losses | 2025: -1,380 | 2024: 1,544 | 2023: 1,137'.
    A 2B model reading '| (1,380) | 1,544 |' tends to pick the wrong column and drop the sign.

    Long tables (> max_rows data rows) are cut to the rows whose label shares a word with the
    question, so the model doesn't copy the whole table back; if nothing matches, all rows are kept."""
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
    if question and len(data) > max_rows:
        q = _words(question)
        keep = [d for d in data if _words(d[0]) & q]
        if keep:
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
def _chart_table(pdf: str, page: int, bbox: tuple, vlm_key: int) -> tuple[str, str]:
    res = derender(pdf, page, list(bbox), _VLM.get(vlm_key), None, ("vector", "plain"))
    if res["table"] is None:
        return "", res["method"] or "none"
    return table_to_text(res["table"]), res["method"]


_VLM: dict[int, object] = {}


def chart_table(pdf: str | Path, page: int, bbox: list[float], vlm=None) -> tuple[str, str]:
    """(table text, method). method: vector (exact, from the PDF) or plain (VLM estimate)."""
    _VLM[id(vlm)] = vlm
    return _chart_table(str(pdf), page, tuple(bbox), id(vlm))


def build_context(item: dict, pdf: str | Path, vlm=None) -> tuple[str, list[str]]:
    """Evidence text for every region of an item, plus the method used per region."""
    parts, methods = [], []
    for i, e in enumerate(item["evidence"], 1):
        kind = e.get("kind", "text")
        head = f"[Evidence {i}: page {e['page']}, {kind}]"
        if kind == "chart":
            txt, m = chart_table(pdf, e["page"], e["bbox"], vlm)
            methods.append(f"chart:{m}")
            note = ("exact values read from the PDF" if m == "vector" else
                    "values ESTIMATED from the chart image; may be off by a few %")
            if txt:
                parts.append(f"{head} data table extracted from the chart ({note}):\n{txt}")
            else:
                parts.append(f"{head} (no data could be extracted; use the image)")
            if m != "vector":   # e.g. raster chart: whatever text the PDF has near it
                extra = rows_to_text(region_rows(pdf, e["page"], e["bbox"]))
                if extra:
                    parts.append(f"[Evidence {i}: text printed in the chart region]\n{extra}")
        elif kind == "table":
            methods.append("table:rows")
            rows = merge_headers(region_rows(pdf, e["page"], e["bbox"]))
            parts.append(f"{head} rows rebuilt from the PDF text (negative values have a minus sign):\n"
                         f"{structure_table(rows, item.get('question'))}")
        else:
            methods.append("text:native")
            p = ingest.open_doc(str(pdf))[e["page"] - 1]
            r = (fitz.Rect(e["bbox"]) + (-PAD, -PAD, PAD, PAD)) & p.rect
            parts.append(f"{head} exact text:\n{' '.join(p.get_text('text', clip=r).split())}")
    return "\n\n".join(parts), methods


# ---------------------------------------------------------------- calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt, "sum": lambda *a: sum(a)}


def safe_eval(expr: str) -> float:
    """Evaluate plain arithmetic (numbers, + - * / **, parentheses, round/abs/min/max/sqrt/sum)."""
    expr = expr.strip().strip("`").replace("−", "-").replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)          # 1,234 -> 1234
    expr = re.sub(r"\$\s?", "", expr)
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
        raise ValueError(f"not allowed: {ast.dump(n)[:60]}")
    return float(ev(ast.parse(expr, mode="eval")))


def apply_calculator(text: str) -> tuple[str, dict]:
    """If the reply has a CALC line, evaluate it and append 'ANSWER: <result>' (the scorer reads the
    last ANSWER line). An explicit CANNOT_DETERMINE answer is kept."""
    calls = re.findall(r"\bCALC\s*[:：]\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    info: dict = {"calc": None, "calc_result": None, "calc_error": None}
    final = re.findall(r"ANSWER\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    if not calls or (final and "CANNOT" in final[-1].upper()):
        return text, info
    info["calc"] = re.split(r";|\bANSWER\b", calls[-1], flags=re.IGNORECASE)[0].strip()
    # a bare number ('CALC: 3.35', 'CALC: (68)') is a lookup, not arithmetic: keep the model's ANSWER
    if not re.search(r"\d\s*[-+*/^×÷]\s*[\d(]|[a-z]\(", info["calc"]):
        info["calc_error"] = "no arithmetic"
        return text, info
    try:
        v = safe_eval(info["calc"])
    except Exception as e:  # noqa: BLE001  keep the model's own answer
        info["calc_error"] = repr(e)
        return text, info
    info["calc_result"] = v
    return f"{text}\nANSWER: {round(v, 4)}", info
