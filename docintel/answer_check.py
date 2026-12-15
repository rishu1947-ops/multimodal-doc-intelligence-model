"""Answer rules that don't depend on the model: is a calculation called for, and is the answer
supported by the evidence?

needs_calculation(question)
    True for questions that ask for a derived number (growth, change, ratio, share, margin, CAGR,
    a sum, a formula written in the question). A lookup question ("what was X in 2025", "which
    year ...") is answered from the evidence, and a CALC the model adds anyway is ignored
    (qa_tools.apply_calculator(lookup=True)).

check(final_answer, calc_expr, context, lookup)
    The evidence gate. A looked-up number must appear in the evidence; every input of a
    calculation must appear in the evidence (small constants such as 1, 100 and year counts
    excepted). An answer that fails is not shown as a number: the system says it cannot determine
    it, which is better than a confident wrong number. A reply with no ANSWER line at all
    (has_answer_line) fails too.

repair_prompt(question, draft)
    Format repair for a reply with no ANSWER line: a 2B model on greedy decoding often answers in
    prose ("The answer is $13.43 billion.") or repeats one sentence until the token limit. One
    short follow-up call shows the model only the question and its own draft, cut where the
    repetition starts, and asks for the ANSWER and SOURCE lines only (offered a CALC line, it
    invented calculations the draft never made). restates(draft, answer): a repaired number must be
    in the draft, or the repair is dropped. The evidence check still runs on the result.

answer_type_ok(question, final_answer)
    'Which year ...' is answered with a year; other 'which ...' questions ('which of the three
    series', 'which segment') with a name, not a bare quantity. Applies to every reply.
"""
from __future__ import annotations

import re

from .qa_tools import FORMULA_DOCS
from .scoring import CANNOT, parse_numbers

_DERIVED = re.compile(
    r"\b(grow|growth|grew|chang|increas|decreas|declin|differen|ratio|margin|cagr|compound|"
    r"combined|excluding|sum of|percentage of|percent of|share of|proportion|how much (more|less|"
    r"higher|lower)|by how (much|many)|times (as|larger|higher)|multiple of)", re.I)
_FORMULA = re.compile(r"\d\s*[-+*/]\s*\d|\w\s/\s\w|divided by|\bminus\b|\bplus\b", re.I)
_OPERAND = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
CONSTANTS = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 100.0, 1000.0}
REL_TOL = 0.01


def needs_calculation(question: str) -> bool:
    return bool(_DERIVED.search(question) or _FORMULA.search(question))


# Generic financial wording -> the named formula (qa_tools.FORMULAS) it calls for. First match wins,
# so the specific phrasings come before the general ones ("percentage points" before "percentage").
_FORMULA_HINTS = [
    (re.compile(r"percentage points?|how many points", re.I), "points_change(new=..., old=...)"),
    (re.compile(r"compound annual|\bcagr\b", re.I), "cagr(start=..., end=..., years=...)"),
    (re.compile(r"\bmargin\b", re.I), "margin(earnings=..., revenue=...)"),
    (re.compile(r"percent(age)?\b.*\b(grow|grew|increas|decreas|declin|chang)|\b(grow|grew|growth)\b", re.I),
     "pct_change(new=..., old=...)"),
    (re.compile(r"percent(age)? of|\bshare of|proportion|as a percent", re.I), "share(part=..., total=...)"),
    (re.compile(r"\bexcluding\b", re.I), "difference(a, b)"),
    (re.compile(r"\bcombined\b|\bsum of\b|\bin total\b", re.I), "total(a, b, ...)"),
    (re.compile(r"\bby how much\b|how much (more|less|higher|lower)|\bchang", re.I), "change(new=..., old=...)"),
]


def formula_hint(question: str) -> str:
    """The named formula a calculation question's wording points to, as a prompt line, or '' for a
    lookup question or wording that matches none of them."""
    if not needs_calculation(question):
        return ""
    for pattern, call in _FORMULA_HINTS:
        if pattern.search(question):
            name = call.split("(")[0]
            return (f"For the calculation use the calculator function {name} ({FORMULA_DOCS[name]}): "
                    f"CALC: {call}\n")
    return ""


def _values(text: str) -> list[float]:
    """Signed numbers in a text: '-1,113' and '(1,113)' are negative, so a lost sign fails."""
    return [n.value for n in parse_numbers(text)]


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= REL_TOL * max(abs(a), abs(b), 1e-9)


def supported(x: float, evidence_numbers: list[float]) -> bool:
    """x appears in the evidence, allowing for rounding and a $bn <-> $mn rescale."""
    return any(_close(x, v) or _close(x, v * 1000) or _close(x * 1000, v) for v in evidence_numbers)


def check(final_answer: str, calc_expr: str | None, context: str, lookup: bool) -> tuple[bool, str]:
    """(supported, reason)."""
    if not final_answer or CANNOT in final_answer.upper():
        return True, "abstained"
    ev = _values(context)
    if calc_expr and not lookup:
        # unsigned: in '13,559 - 8,056' the minus is an operator, not the sign of 8,056
        operands = [float(m.replace(",", "")) for m in _OPERAND.findall(calc_expr)]
        missing = [x for x in operands if x not in CONSTANTS
                   and not supported(x, ev) and not supported(-x, ev)]
        return (not missing), (f"CALC inputs not in evidence: {missing}" if missing else "CALC inputs found")
    nums = parse_numbers(final_answer)
    if not nums:
        return True, "not a number"       # a label answer ('2019', 'Equities') is left alone
    x = nums[0].value
    if supported(x, ev):
        return True, "value found"
    if calc_expr:                         # derived answers come from a CALC; nothing to look up
        return True, "computed"
    return False, f"value {x:g} not in evidence"


def has_answer_line(text: str) -> bool:
    """The reply states an answer (an ANSWER line, or the one the calculator appends). Without one
    the scorer would read the last line, which after a repetition loop is junk."""
    return bool(re.search(r"ANSWER\s*[:：]\s*\S", text, re.I))


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")   # not inside numbers such as 15.0
DRAFT_CHARS = 800


def cut_repetition(text: str, max_chars: int = DRAFT_CHARS) -> str:
    """The text up to the first sentence that repeats an earlier one, at most max_chars."""
    seen, out = set(), []
    for part in _SENTENCE_END.split(text):
        sent = " ".join(part.split())
        if not sent:
            continue
        if sent.lower() in seen:
            break
        seen.add(sent.lower())
        out.append(sent)
    return " ".join(out)[:max_chars]


REPAIR_PROMPT = (
    "Question: {question}\n\n"
    "Draft answer:\n{draft}\n\n"
    "Give the answer the draft states, in exactly these two lines. Do not calculate anything and "
    "add nothing new. On the ANSWER line write only the value (for example 15.0% or $2.26 billion) "
    "or a name, not a sentence.\n"
    "ANSWER: <value or name, or CANNOT_DETERMINE if the draft gives none>\n"
    "SOURCE: page <the page the draft names, if any>"
)
MAX_REPAIRED_WORDS = 8      # a longer ANSWER is a copied sentence: which number is meant is a guess


def repair_prompt(question: str, draft: str) -> str:
    return REPAIR_PROMPT.format(question=question, draft=cut_repetition(draft) or "(empty)")


def parse_repair(reply: str) -> str:
    """The repair reply as 'ANSWER: x' (+ its SOURCE line). Told to write only the value, the model
    often drops the 'ANSWER:' prefix; the reply has one job, so its first line is the answer.
    Empty if there is nothing usable."""
    if has_answer_line(reply):
        return reply
    lines = [ln.strip() for ln in reply.splitlines() if ln.strip()]
    if not lines or re.match(r"SOURCE\s*[:：]", lines[0], re.I):
        return ""
    source = [ln for ln in lines[1:] if re.match(r"SOURCE\s*[:：]", ln, re.I)]
    return "\n".join([f"ANSWER: {lines[0]}"] + source[:1])


def restates(draft: str, final_answer: str) -> bool:
    """The repaired answer comes from the draft: an abstention, a label, or a number the draft
    states (rounding and $bn <-> $mn allowed), in at most MAX_REPAIRED_WORDS words."""
    if not final_answer or CANNOT in final_answer.upper():
        return True
    if len(final_answer.split()) > MAX_REPAIRED_WORDS:
        return False
    nums = parse_numbers(final_answer)
    return not nums or supported(nums[0].value, _values(draft))


_WHICH_YEAR = re.compile(r"\b(which|what) (fiscal |calendar )?year\b", re.I)
_WHICH = re.compile(r"(^|[,;]\s*)which\b", re.I)
_YEAR_ANSWER = re.compile(r"^\s*(19|20)\d\d\s*$")


def answer_type_ok(question: str, final_answer: str) -> tuple[bool, str]:
    """(ok, reason) for the kind of answer the question asks for."""
    a = (final_answer or "").strip()
    if not a or CANNOT in a.upper():
        return True, "abstained"
    if _WHICH_YEAR.search(question):
        return (bool(_YEAR_ANSWER.match(a.strip(" .*"))), "asks for a year")
    if _WHICH.search(question.strip()):
        bare_number = bool(re.fullmatch(r"[\s$€£(+-]*\d[\d,]*(\.\d+)?\s*[)%]?\s*(bn|mn|billion|million)?\.?", a, re.I))
        return (not bare_number, "asks for a name")
    return True, "any"


def gate(text: str, ok: bool) -> str:
    """The reply with the answer withheld when it failed the evidence check."""
    return text if ok else f"{text}\nANSWER: {CANNOT}"
