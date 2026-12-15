"""CLI for the vanilla pipeline.

  python -m docintel.vanilla index annual-report.pdf [--mode markdown]
  python -m docintel.vanilla ask annual-report.pdf "What were net revenues in 2025?"
  python -m docintel.vanilla eval                      # 65 golden questions, writes results/vanilla/<run>/
  python -m docintel.vanilla eval --retrieval-only     # page hit@k only, no model calls
  python -m docintel.vanilla eval --pipeline regions   # layout regions + structured evidence + answer rules
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .index import MODES, ROOT, PageIndex
from .qa import K_IMAGES, K_REGIONS, K_TEXT


def _model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="qwen3.5:4b",
                   help="answering model; qwen3.5:4b since 15 Dec (qwen3-vl:2b-instruct before)")
    p.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    p.add_argument("--base-url", default=None)
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--k-text", type=int, default=K_TEXT, help="pages given to the model as text")
    p.add_argument("--k-images", type=int, default=K_IMAGES, help="pages given to the model as images")
    _mode_arg(p)


def _mode_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=MODES, default="text",
                   help="page chunks as native PDF text, or as Markdown via pymupdf4llm")


def _pipeline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pipeline", choices=["pages", "regions"], default="pages",
                   help="pages: top pages as text + page image (vanilla). regions: layout regions "
                        "(tables, charts, paragraphs) + structured evidence, chart parsers, CALC rules")
    p.add_argument("--k-regions", type=int, default=K_REGIONS, help="regions given to the model")
    p.add_argument("--units", choices=["rows", "regions"], default="rows",
                   help="regions: search tables row by row and keep a place for the best table (rows), "
                        "or search every region whole (regions, the 15 Dec pipeline)")
    p.add_argument("--no-gate", action="store_true",
                   help="regions: show answers that fail the evidence check instead of abstaining")
    p.add_argument("--formulas", action="store_true",
                   help="regions: name the formula a calculation question calls for (points_change, share, "
                        "cagr, ...) in its prompt; off by default (no gain with qwen3-vl:2b)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m docintel.vanilla", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="extract and cache page chunks")
    p.add_argument("pdf", type=Path)
    _mode_arg(p)

    p = sub.add_parser("ask", help="answer one question about a PDF")
    p.add_argument("pdf", type=Path)
    p.add_argument("question")
    p.add_argument("-v", "--verbose", action="store_true", help="print the model's full reply")
    _model_args(p)
    _pipeline_args(p)

    p = sub.add_parser("eval", help="run the golden set end to end")
    p.add_argument("--golden", type=Path, default=ROOT / "data/goldman_2025/golden.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "results/vanilla")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--retrieval-only", action="store_true")
    _model_args(p)
    _pipeline_args(p)

    a = ap.parse_args(argv)
    if a.cmd == "index":
        ix = PageIndex.load(a.pdf, mode=a.mode)
        empty = sum(1 for t in ix.pages if not t.strip())
        print(f"{a.pdf}: {len(ix)} pages indexed as {a.mode} ({empty} empty)")
    elif a.cmd == "ask":
        from ..backends import make_backend
        from ..scoring import extract_final_answer
        from .qa import ask
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(errors="replace")
        vlm = make_backend(a.backend, a.model, a.base_url,
                           **({"num_ctx": a.num_ctx} if a.backend == "ollama" else {}))
        if a.pipeline == "regions":
            from .qa import ask_regions
            from .regions import RegionIndex
            r = ask_regions(RegionIndex.load(a.pdf, units=a.units), a.question, vlm, k=a.k_regions, k_images=a.k_images,
                            gate_answers=not a.no_gate, formulas=a.formulas)
        else:
            r = ask(PageIndex.load(a.pdf, mode=a.mode), a.question, vlm, k_text=a.k_text, k_images=a.k_images)
        if a.verbose:
            print(r["raw"].strip() + "\n" + "-" * 60)
        print(f"Answer:    {r['answer']}")
        if r.get("calc_result") is not None:
            print(f"Computed:  {r['calc']} = {r['calc_result']:.4g}")
        if r.get("supported") is False:
            print(f"Withheld:  {extract_final_answer(r['raw_ungated'])}  ({r['check']})")
        print(f"Source:    page {', '.join(map(str, r['cited']))}"
              + ("" if r["citation_from"] == "model" else "  (top retrieved page; model named none)"))
        print("Retrieved: " + ", ".join(f"p{p} ({s})" for p, s in r["retrieved"])
              + f"   [{r['latency_s']} s]")
    else:
        from .evaluate import run
        run(a.golden, a.model, a.out, backend=a.backend, base_url=a.base_url, num_ctx=a.num_ctx,
            k_text=a.k_text, k_images=a.k_images, limit=a.limit, ids=a.ids,
            retrieval_only=a.retrieval_only, mode=a.mode, pipeline=a.pipeline, k_regions=a.k_regions,
            gate_answers=not a.no_gate, formulas=a.formulas, units=a.units)


if __name__ == "__main__":
    main()
