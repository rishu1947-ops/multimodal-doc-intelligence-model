# Multimodal Financial Document Intelligence

Design: [`research/architecture-report.md`](research/architecture-report.md). Current stage: **Phase 0 baseline** (QA harness) + **Phase 3 start: chart derenderer fine-tune** (Colab).

## Not in this repo
- `annual-report.pdf`: The Goldman Sachs Group, Inc. 2025 Annual Report (public, from Goldman Sachs
  investor relations). Save it at the repo root; tests that need it are skipped without it.
- `checkpoints/`: LoRA adapters (~70 MB each); see `results/derender/` for how they were trained.

## Layout
```
annual-report.pdf            Goldman Sachs Annual Report 2025 (test document)
docintel/
  ingest.py                  page render, evidence crops, native text (page / region)
  scoring.py                 rule-based scorer: units (mn/bn), exact-at-printed-precision, ±tolerance, abstention
  backends.py                Ollama (GPU-enforced) + OpenAI-compatible backends
  baseline.py                zero-shot runner: full_page | crop | page_text | crop_text
  derender.py                chart->JSON table: schema, prompt, parser, cell-level P/R/F1 scorer
  chartgen.py                synthetic financial chart factory (8 chart types, exact gold tables;
                             --format pdf renders via a vector PDF, giving a text layer like real filings)
  chart_vector.py            deterministic derendering of vector PDF charts (bars/stacked/grouped/hbar/
                             lines/combo): fill colours + legend swatches + text layer + axis calibration
  chart_pipeline.py          region -> table: vector parse, else VLM grounded with the exact PDF text, else plain VLM
  eval_charts.py             compares plain / grounded / vector / hybrid strategies
  train_derender.py          Qwen3-VL LoRA SFT + eval (transformers + peft; runs on Colab)
data/goldman_2025/
  build_golden.py            source of truth for the golden set (derivations shown in code)
  golden.jsonl               generated; 32 seed items, verified=false until reviewed
data/charts_real/            real-chart derender eval set (4 GS charts, never trained on; with pdf/page/bbox)
data/synth_charts_pdf/       150 synthetic val charts as PDFs (text layer + drawings)
train/derender_colab.ipynb   Colab notebook: generate -> zero-shot eval -> LoRA -> eval (generated)
scripts/make_colab_notebook.py  writes the notebook + dist/colab_bundle.zip
tests/                       pytest for both scorers and the chart factory
results/<run>/               predictions.jsonl (audit records), summary.md/json
```

## Run
```
python data/goldman_2025/build_golden.py
python -m pytest -q tests
python -m docintel.baseline --model qwen3-vl:2b-instruct            # all 4 conditions
python -m docintel.baseline --ids gs25-c-fin-ficc-2023 --conditions crop_text
```

**GPU only.** The Ollama backend aborts if the model isn't 100% in VRAM. On the 4 GB RTX 3050,
`qwen3-vl:2b-instruct` fits with `num_gpu=99` (~2-7 s per query; needs Ollama >= 0.40; the plain `qwen3-vl:2b` tag is a thinking model that runs out of tokens before answering); `qwen2.5vl:3b` does not (its 6.7 GiB vision graph forces CPU, ~150 s per query).
Bigger models go on a cloud GPU: `--backend openai --base-url http://<host>:8000/v1`.

## Chart derenderer (Colab)
```
python data/charts_real/build_real.py        # real eval crops + gold tables
python scripts/make_colab_notebook.py        # -> train/derender_colab.ipynb, dist/colab_bundle.zip
```
Open the notebook in Colab (GPU runtime), run all, and upload `dist/colab_bundle.zip` when asked
(or put it at `MyDrive/docintel/colab_bundle.zip`). Adapters and results are saved to `MyDrive/docintel/`.
Metric: cell-level F1. A cell counts as correct within 1% for printed labels and 5% for visual estimates.
Series are matched by name, so legend confusion counts as wrong.

## Chart strategies (local, no Colab)
```
python -m docintel.chartgen --out data/synth_charts_pdf --n 0 --n-val 150 --format pdf
python -m docintel.eval_charts --data data/synth_charts_pdf/val.jsonl data/charts_real/real.jsonl
```
Pies, waterfalls and raster (image) charts are not handled by the vector parser; they fall back to the VLM.
