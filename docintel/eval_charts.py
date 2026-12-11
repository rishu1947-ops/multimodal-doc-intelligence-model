"""Compare chart derendering strategies on eval sets with PDF provenance (pdf/page/bbox per row).

Strategies
  plain     VLM, image only (today's baseline)
  grounded  VLM, image + exact PDF text inside the chart
  vector    deterministic parse only (no model); unsupported charts score 0
  hybrid    vector, falling back to grounded

    python -m docintel.eval_charts --data data/synth_charts_pdf/val.jsonl data/charts_real/real.jsonl \
        --strategies plain grounded vector hybrid --model qwen3-vl:2b-instruct
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from .backends import make_backend
from .chart_pipeline import derender
from .derender import aggregate, score_table

# grounded falls back to plain when a chart has no text layer (raster images)
METHODS = {"plain": ("plain",), "grounded": ("grounded", "plain"), "vector": ("vector",),
           "hybrid": ("vector", "grounded", "plain")}


def run(data: list[Path], strategies: list[str], model: str, out: Path, limit: int | None,
        backend: str = "ollama", base_url: str | None = None) -> dict:
    needs_vlm = any(s != "vector" for s in strategies)
    vlm = make_backend(backend, model, base_url, max_tokens=1024) if needs_vlm and backend == "ollama" else (
        make_backend(backend, model, base_url) if needs_vlm else None)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in data:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][:limit]
        root = path.parent
        vlm_cache: dict = {}  # hybrid reuses grounded VLM calls for charts vector can't parse
        for strat in strategies:
            recs, t0 = [], time.time()
            for r in rows:
                pdf = (root / r["pdf"]).resolve()
                img = (root / r["image"]).read_bytes()
                key = (r["id"], "grounded")
                if strat == "hybrid":
                    res = derender(pdf, r["page"], r["bbox"], None, img, ("vector",))
                    if res["table"] is None:
                        res = vlm_cache.get(key) or derender(pdf, r["page"], r["bbox"], vlm, img, ("grounded", "plain"))
                else:
                    res = vlm_cache.get(key) if strat == "grounded" and key in vlm_cache else \
                        derender(pdf, r["page"], r["bbox"], vlm if strat != "vector" else None, img, METHODS[strat])
                    if strat == "grounded":
                        vlm_cache[key] = res
                tol = 0.01 if r.get("labels_printed") else 0.05
                s = score_table(res["table"], r["target"], rel_tol=tol)
                recs.append({"id": r["id"], "type": r["type"], "labels_printed": r.get("labels_printed"),
                             "method": res["method"], **s, "raw": res["raw"],
                             "pred": res["table"], "gold": r["target"]})
            groups = defaultdict(list)
            for x in recs:
                groups["ALL"].append(x)
                groups[f"type={x['type']}"].append(x)
                groups[f"labels={'printed' if x['labels_printed'] else 'estimate'}"].append(x)
            agg = {k: aggregate(v) for k, v in sorted(groups.items(), key=lambda kv: (kv[0] != "ALL", kv[0]))}
            agg["_methods"] = dict(sorted({m: sum(x["method"] == m for x in recs) for m in
                                           {x["method"] for x in recs}}.items(), key=str))
            summary[f"{path.stem}/{strat}"] = agg
            with open(out / f"{path.stem}_{strat}.jsonl", "w", encoding="utf-8") as f:
                for x in recs:
                    f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
            a = agg["ALL"]
            print(f"{path.stem:<6} {strat:<9} n={a['n_charts']:<4} cellF1={a['cell_f1']:.1%} "
                  f"perfect={a['perfect_charts']:.0%} methods={agg['_methods']} ({time.time() - t0:.0f}s)", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def to_markdown(summary: dict) -> str:
    sets = sorted({k.split("/")[0] for k in summary})
    out = []
    for ds in sets:
        strats = [k.split("/")[1] for k in summary if k.startswith(ds + "/")]
        slices = sorted({s for k in summary if k.startswith(ds + "/") for s in summary[k] if not s.startswith("_")},
                        key=lambda s: (s != "ALL", s))
        out += [f"#### {ds}", "", "| slice | " + " | ".join(strats) + " |", "|---|" + "---|" * len(strats)]
        for sl in slices:
            cells = []
            for st in strats:
                v = summary[f"{ds}/{st}"].get(sl)
                cells.append(f"{v['cell_f1']:.1%} / {v['perfect_charts']:.0%} (n={v['n_charts']})" if v else "–")
            out.append(f"| {sl} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out) + "\ncells: cell F1 / share of charts fully correct\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--strategies", nargs="+", default=["plain", "grounded", "vector", "hybrid"])
    ap.add_argument("--model", default="qwen3-vl:2b-instruct")
    ap.add_argument("--backend", default="ollama")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--out", type=Path, default=Path("results/derender/strategies"))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    s = run(a.data, a.strategies, a.model, a.out, a.limit, a.backend, a.base_url)
    md = to_markdown(s)
    (a.out / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
