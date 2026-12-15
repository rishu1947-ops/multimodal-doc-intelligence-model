"""Evaluate the vanilla pipeline on the golden set. Unlike docintel.baseline, the hand-labelled
evidence page/bbox is NOT given to the system: it is used only to score retrieval and citations.

Metrics per slice (ALL, modality=..., source=...):
  answer   scorer verdict (scoring.score), as in the baseline runs
  hit@1    the top retrieved page is a gold evidence page
  hit@k    any gold page is among the k pages shown as text (k = k_text)
  all@k    every gold page is among them (matters for cross questions)
  cite     a cited page is a gold page (unanswerable items count too: they have gold pages)
Region pipeline only:
  region@1 / region@k   the top / any of the k retrieved regions overlaps a gold evidence box
                        (>= 50% of the smaller box, same page)
  values@k   region@k, or every number the answer needs is printed in the retrieved regions (the
             answer for lookups; the recorded inputs, or the answer itself, for derived items;
             check_golden.py next to the golden file). Values printed in several places (p. 96 repeated on
             p. 244) are found in either copy; region@k counts a copy only if the item lists it in
             `alt_evidence` (Morgan Stanley test set), and hit@k likewise.
  ungated  answer before the evidence check (answer_check.gate)
  wrong    a number was given and it is wrong (abstaining is not counted): lower is better
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

from ..backends import GPUPlacementError, make_backend
from ..baseline import UNIT_HINTS, load_golden
from ..scoring import score
from .index import ROOT, PageIndex
from .qa import K_IMAGES, K_REGIONS, K_TEXT, ask, ask_regions, retrieve_evidence

METRICS = ("answer", "ungated", "wrong", "hit@1", "hit@k", "all@k", "region@1", "region@k", "values@k", "cite")
PIPELINES = ("pages", "regions")


def retrieval_flags(retrieved: list, gold_pages: set[int], k: int, alt_pages: set[int] = frozenset()) -> dict:
    """alt_pages: other pages that print the same values (golden `alt_evidence`); they count for
    hit@1 / hit@k but not for all@k, which asks for every page in `evidence`."""
    top = [p for p, _ in retrieved]
    ok = gold_pages | alt_pages
    return {"hit@1": bool(top) and top[0] in ok,
            "hit@k": bool(ok & set(top[:k])),
            "all@k": gold_pages <= set(top[:k])}


def _golden_checker(golden: Path | None = None):
    """The check_golden.py next to the golden file (a script, not a package module); the
    Goldman Sachs one by default."""
    import importlib.util
    path = golden.parent / "check_golden.py" if golden else None
    if not path or not path.exists():
        path = ROOT / "data/goldman_2025/check_golden.py"
    spec = importlib.util.spec_from_file_location("check_golden", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def needed_values(item: dict, cg) -> list[list[float]]:
    """Alternative sets of numbers; the evidence supports the item if every number of one set is
    printed in it. A derived item: its recorded inputs, or the answer itself (p. 95 prints the
    effective tax rate the question asks to compute). Empty when that can't be told from the text
    layer (text answers, unanswerable items)."""
    if item["answer_type"] != "numeric":
        return []
    if item["source"] == "derived":
        inputs = item.get("inputs") or getattr(cg, "DERIVED_INPUTS", {}).get(item["id"])
        return [s for s in (inputs, [item["answer"]]) if s]
    return [[item["answer"]]]


def values_found(item: dict, evidence: list[dict], doc, cg) -> bool:
    sets = needed_values(item, cg)
    if not sets or not evidence:
        return False
    text = " ".join(cg.region_text(doc, e) for e in evidence)
    return any(all(cg.found(v, text) for v in need) for need in sets)


def run(golden: Path, model: str, out_dir: Path, backend: str = "ollama", base_url: str | None = None,
        num_ctx: int = 8192, k_text: int = K_TEXT, k_images: int = K_IMAGES, limit: int | None = None,
        ids: list[str] | None = None, retrieval_only: bool = False, mode: str = "text",
        pipeline: str = "pages", k_regions: int = K_REGIONS, gate_answers: bool = True, formulas: bool = False,
        units: str = "rows") -> Path:
    """pipeline='pages': top pages as text (mode text|markdown) + the top page's image.
    pipeline='regions': layout regions from the markdown conversion, answered with the tools
    path (vanilla/qa.ask_regions); `mode` is then always markdown."""
    from .regions import RegionIndex, overlaps
    if pipeline == "regions":
        mode = "markdown"
    k = k_regions if pipeline == "regions" else k_text
    items = load_golden(golden)
    if ids:
        items = [it for it in items if it["id"] in ids]
    items = items[:limit] if limit else items
    vlm = None if retrieval_only else make_backend(
        backend, model, base_url, **({"num_ctx": num_ctx} if backend == "ollama" else {}))
    tag = "retrieval" if retrieval_only else model.replace(":", "-").replace("/", "-")
    name = ("regions" if units == "rows" else "regions-whole") if pipeline == "regions" else mode
    rdir = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}_{tag}"
    rdir.mkdir(parents=True, exist_ok=True)
    preds = rdir / "predictions.jsonl"
    indexes: dict[str, PageIndex] = {}
    cg, docs = (_golden_checker(golden), {}) if pipeline == "regions" else (None, {})

    with open(preds, "w", encoding="utf-8") as fout:
        for it in items:
            if it["doc"] not in indexes:
                indexes[it["doc"]] = (RegionIndex.load(ROOT / it["doc"], units=units) if pipeline == "regions"
                                      else PageIndex.load(ROOT / it["doc"], mode=mode))
            ix = indexes[it["doc"]]
            gold_pages = {e["page"] for e in it["evidence"]}
            alt_pages = {e["page"] for e in it.get("alt_evidence", [])}
            hint = UNIT_HINTS.get(it.get("unit", ""), "")
            err = None

            def retrieve_only() -> dict:
                if pipeline == "regions":
                    hits, ev = retrieve_evidence(ix, it["question"], k)
                    return {"retrieved": [(r.page, sc) for r, sc in hits], "evidence": ev}
                return {"retrieved": ix.search(it["question"], k=max(k_text, k_images))}

            if retrieval_only:
                res = {**retrieve_only(), "cited": [], "raw": "", "latency_s": 0.0}
            else:
                try:
                    res = (ask_regions(ix, it["question"], vlm, k=k, k_images=k_images, hint=hint,
                                       gate_answers=gate_answers, formulas=formulas) if pipeline == "regions"
                           else ask(ix, it["question"], vlm, k_text=k_text, k_images=k_images, hint=hint))
                except GPUPlacementError:
                    raise                      # never silently fall back to CPU
                except Exception as e:         # keep the run going; record the failure
                    res = {**retrieve_only(), "cited": [], "raw": "", "latency_s": 0.0}
                    err = repr(e)
            s = None if retrieval_only else score(res["raw"], it)
            s_ungated = None if retrieval_only else score(res.get("raw_ungated", res["raw"]), it)
            regions = {}
            if pipeline == "regions":
                ev = res.get("evidence", [])
                gold_boxes = it["evidence"] + it.get("alt_evidence", [])
                on_gold = [any(r["page"] == g["page"] and overlaps(r["bbox"], g["bbox"]) for g in gold_boxes)
                           for r in ev]
                regions = {"region@1": bool(on_gold[:1] and on_gold[0]), "region@k": any(on_gold)}
                if it["doc"] not in docs:
                    import fitz
                    docs[it["doc"]] = fitz.open(ROOT / it["doc"])
                regions["values@k"] = regions["region@k"] or values_found(it, ev, docs[it["doc"]], cg)
            rec = {"id": it["id"], "modality": it["modality"], "source": it["source"],
                   "question": it["question"], "gold": it["answer"], "gold_pages": sorted(gold_pages),
                   **retrieval_flags(res["retrieved"], gold_pages, k, alt_pages), **regions,
                   "cite": bool((gold_pages | alt_pages) & set(res["cited"])) if not retrieval_only else None,
                   "answer": s.correct if s else None,
                   "ungated": s_ungated.correct if s_ungated else None,
                   "wrong": (not s.correct and not s.abstained) if s else None,
                   "parsed": s.parsed if s else None,
                   "score_reason": s.reason if s else None, "error": err,
                   "final": res.get("answer"),
                   **{key: v for key, v in res.items() if key not in ("question", "answer")}}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            mark = "   " if s is None else ("OK " if s.correct else ("ERR" if err else "-- "))
            top = [p for p, _ in res["retrieved"]]
            print(f"{mark} {it['id']:<24} gold_p={sorted(gold_pages)!s:<10} top={top!s:<16} "
                  f"gold={it['answer']!s:<10.10} pred={(s.parsed if s else '')!s:<12.12} "
                  f"{res['latency_s']:5.1f}s")

    summary = summarize(preds)
    summary.update({"model": None if retrieval_only else model, "mode": mode, "pipeline": pipeline,
                    "k": k, "k_text": k_text, "k_images": k_images, "gate": gate_answers, "formulas": formulas,
                    "units": units if pipeline == "regions" else None, "golden": str(golden)})
    (rdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (rdir / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    print("\n" + to_markdown(summary))
    return rdir


def summarize(preds: Path) -> dict:
    recs = [json.loads(ln) for ln in open(preds, encoding="utf-8")]
    agg: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in recs:
        for key in ("ALL", f"modality={r['modality']}", f"source={r['source']}"):
            for m in METRICS:
                if r.get(m) is not None:
                    agg[key][m][0] += int(r[m])
                    agg[key][m][1] += 1
    lat = [r["latency_s"] for r in recs if r.get("latency_s")]
    return {"slices": {k: {m: {"correct": c, "n": n} for m, (c, n) in v.items()}
                       for k, v in sorted(agg.items(), key=lambda kv: (kv[0] != "ALL", kv[0]))},
            "n": len(recs), "mean_latency_s": round(sum(lat) / len(lat), 2) if lat else None}


def to_markdown(summary: dict) -> str:
    metrics = [m for m in METRICS if any(m in v for v in summary["slices"].values())]
    who = f"`{summary['model']}`" if summary.get("model") else "retrieval only"
    lines = [f"### End-to-end: {who}, pipeline={summary.get('pipeline', 'pages')}, "
             f"mode={summary.get('mode', 'text')}, k={summary.get('k', summary.get('k_text'))}, "
             f"k_images={summary.get('k_images')}", "",
             "| slice | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for key, v in summary["slices"].items():
        cells = [f"{v[m]['correct'] / v[m]['n']:.0%} ({v[m]['correct']}/{v[m]['n']})" if m in v else "–"
                 for m in metrics]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    if summary.get("mean_latency_s") is not None:
        lines.append(f"\nMean latency: {summary['mean_latency_s']} s per question.")
    return "\n".join(lines) + "\n"
