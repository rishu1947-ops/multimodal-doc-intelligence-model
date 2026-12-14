"""Question decomposition for multi-source questions (problems log 3.6).

"Using A for 2025 from the financing chart and B for 2025 from the segment table, what percentage
of B came from A?" asked in one go, a 2B model picks the wrong row (the firm-wide total instead of
the segment) or loops repeating the evidence. Here each part is looked up on its own, shown only
the evidence of its source; then a final call sees only the looked-up values and writes the CALC.

Only questions that name two or more sources ("... from the text and ... from the chart") are
decomposed; anything that does not parse, or a lookup that returns no value, falls back to the
single call (`answer` returns None).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from . import ingest
from .qa_tools import build_context, normalize_negative

_ASK = re.compile(r"^\s*using\s+(.+?),\s*((?:what|how|by|which|in|did|was|were)\b.+)$", re.I | re.S)
_PART = re.compile(r"\s*(?:and\s+)?(.+?)\s+from\s+(?:the\s+)?(.+?)(?=\s+and\s+|$)", re.I | re.S)
_KINDS = (("chart", "chart"), ("graph", "chart"), ("table", "table"), ("statement", "table"),
          ("text", "text"), ("narrative", "text"), ("discussion", "text"))

SYSTEM_LOOKUP = (
    "You find numbers in extracted evidence from a company's annual report. Copy each number "
    "exactly as it appears in the evidence, with its sign. Never calculate."
)
PROMPT_LOOKUP = (
    "Evidence:\n{ctx}\n\n"
    "Find this in the evidence: {what}\n"
    "If it names several quantities (e.g. 'A and B'), give each one separately. Reply only with "
    "one line per quantity, in the form:\n"
    "VALUE: <quantity and year> = <number>\n"
    "Example: for 'Find this in the evidence: net revenues for 2024' reply\n"
    "VALUE: net revenues 2024 = 1,234"
)
_NUM = r"[-+]?\$?[ \t]?\(?-?\$?[\d,]*\.?\d+\)?"
# what a 2B model writes instead of the VALUE form: 'FICC: 2025 = $14.52 billion', '... 2025: $16,679'
_LOOSE = re.compile(rf"^(.*?\S)[ \t]*[=:][ \t]*({_NUM})[ \t]*(%|billion|million|bn|mn)?[ \t.]*$", re.I | re.M)
_VALUE = re.compile(r"VALUE[ \t]*[:：][ \t]*(.+?)[ \t]*=[ \t]*(-?\$?[ \t]?\(?-?\$?[\d,]*\.?\d+\)?[ \t]?%?)", re.I)


def split_question(question: str) -> tuple[list[tuple[str, str]], str] | None:
    """'Using A from the X and B from the Y, <ask>' -> ([(A, X), (B, Y)], <ask>); else None.
    One source only ('Using the segment table, ...') is not split."""
    m = _ASK.match(question)
    if not m:
        return None
    parts = [(w.strip(), s.strip().replace("'", "").replace('"', "")) for w, s in _PART.findall(m.group(1))]
    if len(parts) < 2 or not all(w and s for w, s in parts):
        return None
    return parts, m.group(2).strip()


def source_kind(source: str) -> str | None:
    s = source.lower()
    for word, kind in _KINDS:
        if word in s:
            return kind
    return None


def evidence_for(parts: list[tuple[str, str]], evidence: list[dict]) -> list[list[int]] | None:
    """Evidence indices for each part, by the kind of source it names ('chart', 'table', 'text').
    None if some part has no evidence of its kind."""
    groups = []
    for _, src in parts:
        kind = source_kind(src)
        idx = [i for i, e in enumerate(evidence) if kind and e.get("kind", "text") == kind]
        if not idx:
            return None
        groups.append(idx)
    return groups


def parse_values(text: str) -> list[tuple[str, str]]:
    """'VALUE: name = number' lines -> [(name, number)]; '(1,380)' becomes '-1,380' (CALC would
    read the parentheses as grouping). Without any VALUE line, every line that ends in
    '= number' or ': number' counts (the number after the last '=' or ':'); a line with more
    text after its number ('+23% (a growth rate, not the value)') does not."""
    found = [(n, v, "") for n, v in _VALUE.findall(text)]
    if not found:
        found = [(m.group(1), m.group(2), "%" if m.group(3) == "%" else "") for m in _LOOSE.finditer(text)
                 if not re.match(r"\s*(ANSWER|CALC)\b", m.group(1), re.I)]
    return [(name.strip(" -*`|:="), normalize_negative(num.replace(" ", "").replace("\t", "")) + pct)
            for name, num, pct in found]


def answer(item: dict, pdf: str | Path, vlm, with_images: bool,
           final_prompt: Callable[[str], str], system: str) -> dict | None:
    """Lookups, then one combining call. Returns {text, latency_s, usage, n_images, decomp}, or
    None when the question is not decomposable (the caller then asks in one call)."""
    split = split_question(item["question"])
    if not split:
        return None
    parts, _ = split
    groups = evidence_for(parts, item["evidence"])
    if not groups:
        return None

    lookups, values, lat, n_img = [], [], 0.0, 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for (what, src), idx in zip(parts, groups):
        ctx, _ = build_context(item, pdf, vlm, only=idx, question=what)
        imgs = [ingest.render_crop(pdf, item["evidence"][i]["page"], item["evidence"][i]["bbox"])
                for i in idx] if with_images else []
        r = vlm.ask(PROMPT_LOOKUP.format(ctx=ctx, what=what), images=imgs, system=SYSTEM_LOOKUP)
        lat += r.latency_s
        n_img += len(imgs)
        for k in usage:
            usage[k] += (r.usage or {}).get(k, 0) or 0
        found = parse_values(r.text)
        lookups.append({"what": what, "source": src, "evidence": [i + 1 for i in idx],
                        "raw": r.text, "values": found})
        if not found:
            return {"fallback": True, "latency_s": lat, "usage": usage, "decomp": lookups}
        # one value: name it with the question's own words ('2025 = 11,450' loses what it is)
        # several: keep the part's words too ('FICC and Equities net revenues for 2025: FICC 2025')
        values += [(what, found[0][1])] if len(found) == 1 else [(f"{what}: {n}", v) for n, v in found]

    note = ""
    if "all dollar amounts below are in $ millions" in build_context(item, pdf, vlm, only=[])[0]:
        note = "All dollar amounts are in $ millions.\n"
    block = note + "\n".join(f"- {name} = {num}" for name, num in values)
    r = vlm.ask(final_prompt(f"Values looked up in the evidence:\n{block}"), images=[], system=system)
    for k in usage:
        usage[k] += (r.usage or {}).get(k, 0) or 0
    return {"text": r.text, "latency_s": lat + r.latency_s, "usage": usage, "n_images": n_img,
            "decomp": lookups}
