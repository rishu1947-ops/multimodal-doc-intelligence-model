"""Phase-0 zero-shot baseline: same questions, different evidence conditions.

Conditions
  full_page  - rendered evidence page(s) at PAGE_DPI (what "send the PDF to a VLM" approximates)
  crop       - only the evidence region(s), rendered at CROP_DPI (report: cropping helps a lot)
  page_text  - native PDF text layer only, no image (the "OCR -> text LLM" alternative)
  crop_text  - evidence crop(s) + the exact native text inside each crop, with positions
               (report: use native PDF text wherever it exists; the VLM only has to ground it)
  tools      - evidence crop(s) + STRUCTURED evidence (charts -> data tables via the vector parser
               or VLM derenderer, tables -> rows, text -> exact text) + a calculator: the model
               writes arithmetic as `CALC: <expr>` and Python computes it (qa_tools.py)
  tools_noimg - same as tools without the images
  Under both tools conditions a question that names several sources ("Using A from the chart
  and B from the table, ...") is decomposed: one lookup per part, then a combining call
  (decompose.py). --no-decompose turns this off.

Usage
  python -m docintel.baseline --golden data/goldman_2025/golden.jsonl \
      --model qwen3-vl:2b-instruct --conditions full_page crop page_text crop_text
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from . import decompose, ingest
from .backends import GPUPlacementError, make_backend
from .qa_tools import apply_calculator, build_context
from .scoring import score

ROOT = Path(__file__).resolve().parent.parent

SYSTEM = (
    "You are a meticulous financial analyst reading a company's annual report. "
    "Answer only from the provided evidence. Read chart legends and data labels carefully; "
    "if a value is not printed, estimate it from the axes. Do arithmetic step by step. "
    "If the evidence does not contain the answer, reply ANSWER: CANNOT_DETERMINE."
)
PROMPT = (
    "Question: {question}\n"
    "{unit_hint}"
    "Think briefly, then finish with exactly one final line of the form:\n"
    "ANSWER: <value>"
)
SYSTEM_TOOLS = (
    "You are a meticulous financial analyst answering questions about a company's annual report. "
    "Answer only from the evidence. The data tables were extracted from the document for you: "
    "copy numbers from them exactly. Never do arithmetic yourself. If the answer needs any "
    "calculation, write it as a Python expression on a line starting with 'CALC:' using only "
    "numbers copied from the evidence; it will be computed for you. "
    "If the evidence does not contain what is asked (e.g. a year that is not shown), "
    "reply ANSWER: CANNOT_DETERMINE."
)
PROMPT_TOOLS = (
    "Examples of the required format:\n"
    "- Q: What was X in 2023? -> ANSWER: 7.41\n"
    "- Q: By what percentage did X grow from 2021 to 2025? -> CALC: (8.62 / 5.17 - 1) * 100\n"
    "  ANSWER: CALC\n"
    "- Q: What was the compound annual growth rate over 4 years? -> CALC: ((182.40 / 100) ** (1 / 4) - 1) * 100\n"
    "  ANSWER: CALC\n"
    "- Q: What was A excluding B? -> CALC: 23.05 - 6.48\n  ANSWER: CALC\n"
    "- Q: What percentage of A and B combined came from C? -> CALC: 2.5 / (12.0 + 8.4) * 100\n"
    "  ANSWER: CALC\n"
    "- Q: Which year had the highest X? -> ANSWER: 2019\n"
    "- Q: What was X in a year the evidence does not show? -> ANSWER: CANNOT_DETERMINE\n\n"
    "Question: {question}\n"
    "{unit_hint}"
    "Name the evidence row/column you use in one short line, then give CALC (only if arithmetic "
    "is needed) and finish with the ANSWER line."
)
UNIT_HINTS = {
    "usd_bn": "Give the number in billions of US dollars (e.g. 12.34).\n",
    "usd_mn": "Give the number in millions of US dollars (e.g. 123).\n",
    "usd": "Give the number in US dollars.\n",
    "usd_tn": "Give the number in trillions of US dollars (e.g. 1.2).\n",
    "usd_k": "Give the number in thousands of US dollars (e.g. 850).\n",
    "bps": "Give the number in basis points (e.g. 25).\n",
    "ratio": "Give the ratio as a plain number (e.g. 12.3).\n",
    "pct": "Give the number as a percentage without the % sign (e.g. 12.5).\n",
    "index": "Give the number as it would appear on the chart's value axis.\n",
}


def load_golden(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip() and not ln.startswith("//")]


def build_inputs(item: dict, condition: str, pdf: Path, vlm=None) -> tuple[list[bytes], str]:
    """Return (images, extra_text_context) for an item under a condition."""
    ev = item["evidence"]
    if condition in ("tools", "tools_noimg"):
        ctx, _ = build_context(item, pdf, vlm)
        imgs = [] if condition == "tools_noimg" else [ingest.render_crop(pdf, e["page"], e["bbox"]) for e in ev]
        return imgs, ctx
    if condition == "full_page":
        pages = sorted({e["page"] for e in ev})
        return [ingest.render_page(pdf, p) for p in pages], ""
    if condition == "crop":
        return [ingest.render_crop(pdf, e["page"], e["bbox"]) for e in ev], ""
    if condition == "page_text":
        pages = sorted({e["page"] for e in ev})
        txt = "\n\n".join(f"[Page {p} text]\n{ingest.page_text(pdf, p)}" for p in pages)
        return [], txt
    if condition == "crop_text":
        imgs = [ingest.render_crop(pdf, e["page"], e["bbox"]) for e in ev]
        txt = "\n\n".join(
            f"[Image {i + 1}: page {e['page']} region; exact text printed inside it, "
            f"PDF coordinates, y grows downward]\n{ingest.region_text(pdf, e['page'], e['bbox'])}"
            for i, e in enumerate(ev))
        return imgs, txt
    raise ValueError(condition)


def run(golden_path: Path, model: str, conditions: list[str], out_dir: Path,
        base_url: str | None, limit: int | None, ids: list[str] | None,
        backend: str = "ollama", num_ctx: int = 8192, decomp: bool = True) -> Path:
    items = load_golden(golden_path)
    if ids:
        items = [it for it in items if it["id"] in ids]
    items = items[:limit] if limit else items
    kw = {"num_ctx": num_ctx} if backend == "ollama" else {}
    vlm = make_backend(backend, model, base_url, **kw)
    run_id = time.strftime("%Y%m%d-%H%M%S") + "_" + model.replace(":", "-").replace("/", "-")
    rdir = out_dir / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    preds_path = rdir / "predictions.jsonl"

    with open(preds_path, "w", encoding="utf-8") as fout:
        for cond in conditions:
            for it in items:
                pdf = ROOT / it["doc"]
                tools = cond.startswith("tools")
                question_prompt = (PROMPT_TOOLS if tools else PROMPT).format(
                    question=it["question"], unit_hint=UNIT_HINTS.get(it.get("unit", ""), ""))
                calc, dec, images = {}, None, []
                try:
                    if tools and decomp:
                        dec = decompose.answer(it, pdf, vlm, with_images=cond == "tools",
                                               final_prompt=lambda c: f"Evidence:\n{c}\n\n{question_prompt}",
                                               system=SYSTEM_TOOLS)
                    if dec and not dec.get("fallback"):
                        text, lat, usage, err = dec["text"], dec["latency_s"], dec["usage"], None
                        n_images = dec["n_images"]
                    else:
                        images, ctx = build_inputs(it, cond, pdf, vlm if tools else None)
                        prompt = (f"{'Evidence' if tools else 'Document text'}:\n{ctx}\n\n{question_prompt}"
                                  if ctx else question_prompt)
                        resp = vlm.ask(prompt, images=images, system=SYSTEM_TOOLS if tools else SYSTEM)
                        text, lat, usage, err = resp.text, resp.latency_s, resp.usage, None
                        n_images = len(images)
                        if dec:                     # a lookup found nothing: count its time too
                            lat += dec["latency_s"]
                    if tools:
                        text, calc = apply_calculator(text)
                except GPUPlacementError:
                    raise  # never silently fall back to CPU
                except Exception as e:  # keep the run going; record the failure
                    text, lat, usage, err, n_images = "", 0.0, None, repr(e), len(images)
                s = score(text, it)
                rec = {
                    # audit packet (report section 3.4): inputs, raw output, parse, verdict
                    "id": it["id"], "condition": cond, "model": model,
                    "modality": it["modality"], "source": it["source"],
                    "question": it["question"], "gold": it["answer"],
                    "parsed": s.parsed, "correct": s.correct, "abstained": s.abstained,
                    "score_reason": s.reason, "raw": text, "latency_s": round(lat, 2),
                    "usage": usage, "n_images": n_images, "error": err, **calc,
                    **({"decomp": dec["decomp"], "decomp_fallback": bool(dec.get("fallback"))} if dec else {}),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                mark = "OK " if s.correct else ("ERR" if err else "-- ")
                print(f"[{cond:9s}] {mark} {it['id']:<22} gold={it['answer']!s:<10} "
                      f"pred={s.parsed!s:<12.12} {lat:5.1f}s")

    summary = summarize(preds_path)
    (rdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (rdir / "summary.md").write_text(to_markdown(summary, model), encoding="utf-8")
    print("\n" + to_markdown(summary, model))
    return rdir


def summarize(preds_path: Path) -> dict:
    recs = [json.loads(ln) for ln in open(preds_path, encoding="utf-8")]
    agg: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in recs:
        for key in ("ALL", f"modality={r['modality']}", f"source={r['source']}"):
            cell = agg[r["condition"]][key]
            cell[0] += int(r["correct"])
            cell[1] += 1
    lat = defaultdict(list)
    for r in recs:
        lat[r["condition"]].append(r["latency_s"])
    return {
        "by_condition": {c: {k: {"correct": v[0], "n": v[1], "acc": round(v[0] / v[1], 3)}
                             for k, v in sorted(d.items())} for c, d in agg.items()},
        "mean_latency_s": {c: round(sum(v) / len(v), 2) for c, v in lat.items()},
    }


def to_markdown(summary: dict, model: str) -> str:
    conds = list(summary["by_condition"])
    keys = sorted({k for d in summary["by_condition"].values() for k in d},
                  key=lambda k: (k != "ALL", k))
    lines = [f"### Zero-shot baseline: `{model}`", "",
             "| slice | " + " | ".join(conds) + " |",
             "|---|" + "---|" * len(conds)]
    for k in keys:
        cells = []
        for c in conds:
            v = summary["by_condition"][c].get(k)
            cells.append(f"{v['acc']:.0%} ({v['correct']}/{v['n']})" if v else "–")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines.append("| mean latency (s) | " + " | ".join(
        str(summary["mean_latency_s"][c]) for c in conds) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, default=ROOT / "data/goldman_2025/golden.jsonl")
    ap.add_argument("--model", default="qwen3-vl:2b-instruct")
    ap.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--conditions", nargs="+",
                    default=["full_page", "crop", "page_text", "crop_text", "tools"])
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--no-decompose", action="store_true",
                    help="ask multi-source questions in one call instead of part by part")
    a = ap.parse_args()
    run(a.golden, a.model, a.conditions, a.out, a.base_url, a.limit, a.ids,
        backend=a.backend, num_ctx=a.num_ctx, decomp=not a.no_decompose)


if __name__ == "__main__":
    main()
