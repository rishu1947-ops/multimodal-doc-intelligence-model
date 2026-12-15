"""Vanilla answering: retrieved pages -> VLM -> answer with a page citation.

The model sees the native text of the top `k_text` pages and an image of the top `k_images`
pages. Arithmetic goes through the CALC calculator (qa_tools.apply_calculator); the model names
the page it used on a `SOURCE: page N` line.
"""
from __future__ import annotations

import re

from .. import ingest
from ..qa_tools import apply_calculator
from ..scoring import extract_final_answer
from .index import PageIndex

K_TEXT = 3
K_IMAGES = 1
MAX_PAGE_CHARS = 7000   # longest page in the GS report is ~6,200; a guard for other documents

SYSTEM = (
    "You answer questions about a document using only the pages provided. Each page's text is "
    "labelled with its page number. Copy numbers exactly as printed. Never do arithmetic "
    "yourself: if the answer needs a calculation, write it as a Python expression on a line "
    "starting with 'CALC:' using numbers copied from the pages; it will be computed for you. "
    "If the pages do not contain the answer, reply ANSWER: CANNOT_DETERMINE."
)
PROMPT = (
    "{evidence}\n\n"
    "Question: {question}\n"
    "{hint}"
    "Finish with these lines:\n"
    "CALC: <expression>   (only if a calculation is needed)\n"
    "ANSWER: <the value, or CALC if you wrote a CALC line>\n"
    "SOURCE: page <number of the page the answer comes from>"
)

_SOURCE = re.compile(r"SOURCE\s*[:：]\s*(.+)", re.IGNORECASE)


def parse_sources(text: str) -> list[int]:
    """Page numbers named on the reply's SOURCE line(s), in order, without repeats."""
    pages: list[int] = []
    for line in _SOURCE.findall(text):
        for n in re.findall(r"\d+", line):
            if int(n) not in pages:
                pages.append(int(n))
    return pages


def build_prompt(index: PageIndex, question: str, text_pages: list[int], image_pages: list[int],
                 hint: str = "") -> str:
    blocks = []
    for p in text_pages:
        t = index.text(p)
        if len(t) > MAX_PAGE_CHARS:
            t = t[:MAX_PAGE_CHARS] + "\n[... page text cut ...]"
        blocks.append(f"[Page {p}]\n{t or '(no text on this page)'}")
    if image_pages:
        blocks.append("The attached image" + ("s show pages " if len(image_pages) > 1 else " shows page ")
                      + ", ".join(map(str, image_pages)) + ".")
    return PROMPT.format(evidence="\n\n".join(blocks), question=question, hint=hint)


K_REGIONS = 3
K_PER_PART = 2      # regions per part of a multi-source question
SOURCE_LINE = "\nThen a last line: SOURCE: page <number of the page the answer comes from>"


def retrieve_evidence(rindex, question: str, k: int = K_REGIONS,
                      table_slot: bool | None = None) -> tuple[list, list[dict]]:
    """Evidence regions for a question, as golden-style evidence entries.

    A question naming several sources ('Using A from the chart and B from the table, ...') gets
    the best region of the named kind for each part; otherwise the top-k regions, restricted to
    charts or tables when the question names exactly one of them. A question that names no kind
    keeps a place for the best table (RegionIndex.search, table_slot); by default only with row
    units, so units="regions" reproduces the 15 Dec pipeline."""
    from .. import decompose
    from .regions import kind_hint

    split = decompose.split_question(question)
    hits: list = []
    if split:
        for what, src in split[0]:
            hits += [h for h in rindex.search(f"{what} {src}", k=K_PER_PART, kind=decompose.source_kind(src))
                     if h[0] not in [r for r, _ in hits]]
    if table_slot is None:
        table_slot = getattr(rindex, "units", "regions") == "rows"
    if not hits:
        kind = kind_hint(question)
        hits = ((kind and rindex.search(question, k=k, kind=kind))
                or rindex.search(question, k=k, table_slot=table_slot))
    return hits, [r.evidence() for r, _ in hits]


def ask_regions(rindex, question: str, vlm, k: int = K_REGIONS, k_images: int = K_IMAGES,
                hint: str = "", decomp: bool = True, gate_answers: bool = True, repair: bool = True,
                formulas: bool = False) -> dict:
    """Retrieve regions, then answer exactly as the `tools` condition does on hand-drawn evidence:
    structured tables, chart data tables (vector / raster parser, else VLM), exact text, unit
    alignment, decomposition of multi-source questions, CALC. Then the answer rules: CALC ignored
    on lookup questions, and the evidence check (answer_check). A reply with no ANSWER line gets
    one format-repair call (answer_check.repair_prompt) before the checks; the answer must also be
    of the kind the question asks for (answer_check.answer_type_ok).

    formulas=True: a calculation question's prompt names the one formula (qa_tools.FORMULAS) its
    wording calls for (answer_check.formula_hint); lookup questions and formulas=False get the
    15 Dec prompt. Off by default: with qwen3-vl:2b it gave no gain (Phase 1 in
    docs/next-steps-plan.md); kept for testing bigger models."""
    from .. import answer_check, decompose
    from ..baseline import PROMPT_TOOLS, SYSTEM_TOOLS
    from ..qa_tools import build_context

    hits, evidence = retrieve_evidence(rindex, question, k)
    base = {"question": question, "retrieved": [(r.page, s) for r, s in hits], "evidence": evidence}
    if not hits:
        return {**base, "answer": "CANNOT_DETERMINE", "raw": "", "raw_ungated": "", "cited": [],
                "citation_from": "none", "latency_s": 0.0, "usage": None, "n_images": 0, "calc": None,
                "calc_result": None, "calc_error": None, "check": "no evidence", "supported": True}
    item = {"question": question, "evidence": evidence}
    pdf = rindex.pdf
    lookup = not answer_check.needs_calculation(question)
    # lookup questions get the plain prompt: offered formulas, the 2B model called one on almost
    # every lookup ('highest VaR' -> difference(115.8, 84.8)); see docs/next-steps-plan.md, Phase 1
    formula_hint = answer_check.formula_hint(question) if formulas else ""
    question_prompt = PROMPT_TOOLS.format(question=question, unit_hint=hint + formula_hint)

    dec = None
    if decomp:
        dec = decompose.answer(item, pdf, vlm, with_images=k_images > 0,
                               final_prompt=lambda c: f"Evidence:\n{c}\n\n{question_prompt}",  # no pages shown: no SOURCE
                               system=SYSTEM_TOOLS)
    ctx, methods = build_context(item, pdf, vlm)
    if dec and not dec.get("fallback"):
        text, lat, usage, n_images = dec["text"], dec["latency_s"], dec["usage"], dec["n_images"]
    else:
        images = [ingest.render_crop(pdf, e["page"], e["bbox"]) for e in evidence[:k_images]]
        resp = vlm.ask(f"Evidence:\n{ctx}\n\n{question_prompt}{SOURCE_LINE}", images=images,
                       system=SYSTEM_TOOLS)
        text, lat, usage, n_images = resp.text, resp.latency_s, resp.usage, len(images)
        if dec:
            lat += dec["latency_s"]
    draft = None
    calc_answers = not lookup and apply_calculator(text)[1]["calc_result"] is not None
    # prose answer or repetition loop; a valid CALC on a calculation question is an answer already
    if repair and not answer_check.has_answer_line(text) and not calc_answers:
        fix = vlm.ask(answer_check.repair_prompt(question, text))
        lat += fix.latency_s
        fixed = answer_check.parse_repair(fix.text)
        if fixed and answer_check.restates(text, extract_final_answer(fixed)):
            draft, text = text, fixed
    text, calc = apply_calculator(text, lookup=lookup)
    final = extract_final_answer(text)
    checked_ctx = ctx + ("\n" + "\n".join(f"{v['what']}: {x[1]}" for v in dec["decomp"] for x in v["values"])
                         if dec else "")
    ok, why = answer_check.check(final, calc.get("calc") if calc.get("calc_result") is not None else None,
                                 checked_ctx, lookup)
    if not answer_check.has_answer_line(text):      # e.g. a repetition loop that never answered
        ok, why = False, "no ANSWER line"
    elif ok:
        type_ok, type_why = answer_check.answer_type_ok(question, final)
        if not type_ok:
            ok, why = False, f"answer type: {type_why}"
    gated = answer_check.gate(text, ok) if gate_answers else text

    pages = sorted({e["page"] for e in evidence})
    cited = [p for p in parse_sources(text) if p in pages]
    citation_from = "model" if cited else "top_hit"
    if not cited:
        cited = [evidence[0]["page"]]
    return {**base, "answer": extract_final_answer(gated), "raw": gated, "raw_ungated": text,
            "lookup": lookup, "supported": ok, "check": why, "methods": methods, "context": checked_ctx,
            "cited": cited, "citation_from": citation_from, "latency_s": round(lat, 2), "usage": usage,
            "n_images": n_images, "repaired": draft is not None, "draft": draft, **calc,
            **({"decomp": dec["decomp"], "decomp_fallback": bool(dec.get("fallback"))} if dec else {})}


def ask(index: PageIndex, question: str, vlm, k_text: int = K_TEXT, k_images: int = K_IMAGES,
        hint: str = "") -> dict:
    """Retrieve, ask the VLM, apply the calculator. Returns an audit record."""
    hits = index.search(question, k=max(k_text, k_images))
    text_pages = [p for p, _ in hits[:k_text]]
    image_pages = [p for p, _ in hits[:k_images]]
    shown = set(text_pages) | set(image_pages)
    if not hits:
        return {"question": question, "answer": "CANNOT_DETERMINE", "raw": "", "retrieved": [],
                "cited": [], "citation_from": "none", "latency_s": 0.0, "usage": None,
                "n_images": 0, "calc": None, "calc_result": None, "calc_error": None}

    prompt = build_prompt(index, question, text_pages, image_pages, hint)
    images = [ingest.render_page(index.pdf, p) for p in image_pages]
    resp = vlm.ask(prompt, images=images, system=SYSTEM)
    text, calc = apply_calculator(resp.text)

    cited = [p for p in parse_sources(text) if p in shown]
    citation_from = "model" if cited else "top_hit"
    if not cited:                      # model named no shown page: cite the best retrieved one
        cited = [hits[0][0]]
    return {"question": question, "answer": extract_final_answer(text), "raw": text,
            "retrieved": hits, "text_pages": text_pages, "image_pages": image_pages,
            "cited": cited, "citation_from": citation_from, "latency_s": round(resp.latency_s, 2),
            "usage": resp.usage, "n_images": len(images), **calc}
