# Multimodal Financial Document Intelligence

Reading the numbers out of charts in financial reports, so an LLM can answer questions about them with evidence. The system turns each chart into a structured data table (chart **derendering**), using a deterministic vector-PDF parser where it can and a **LoRA fine-tuned Qwen3-VL-2B** vision-language model where it can't. It is tested on the **Goldman Sachs 2025 Annual Report**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/VLM-Qwen3--VL--2B-7B61FF)
![Fine-tuning](https://img.shields.io/badge/LoRA-PEFT-orange)

## Why

Charts are where frontier models do worst on financial documents: they mix up legend colours, read the total bar instead of a segment, and misjudge axes. This project treats a chart as data to be extracted and checked, not as an image to guess from.

## How it works

```mermaid
flowchart LR
    P[PDF page] --> C[Chart region crop]
    C --> V{Vector chart?}
    V -->|yes| D[Deterministic parser<br/>fills, legend swatches,<br/>text layer, axis calibration]
    V -->|no / pie / waterfall| G[Qwen3-VL-2B + LoRA<br/>grounded with exact PDF text]
    D --> T[JSON data table]
    G --> T
    T --> S[Cell-level scorer<br/>units, precision, tolerance]
```

- **Synthetic chart factory:** 8 chart types (bar, grouped, stacked, horizontal, line, combo, pie, waterfall) with exact gold tables, rendered as vector PDFs so they have a text layer like real filings.
- **Vector parser:** reads bars and lines straight from PDF drawing commands, matches colours to legend swatches and calibrates axes from tick labels. No model needed.
- **VLM fallback:** Qwen3-VL-2B-Instruct fine-tuned with LoRA (r=16) on 4,000 synthetic charts on a Colab T4.
- **Scoring:** cell-level precision/recall/F1 with unit handling (mn/bn), exact match at printed precision, ±tolerance for visual estimates, and credit for abstaining.

## Results

**LoRA fine-tune of Qwen3-VL-2B** (cell-level F1, 150 held-out synthetic charts):

| | Base model | + LoRA |
|---|---|---|
| Cell F1 | 68.2% | **87.0%** |
| Charts fully correct | 42% | **74%** |
| Valid JSON output | 100% | 100% |

**Deterministic vector parser** on the same 150 charts: **94.0% cell F1**, and 100% on stacked, grouped and horizontal bars. On the real Goldman Sachs charts it reads all 3 stacked-bar charts perfectly.

Write-up of the run, including failure cases on real charts: [`results/derender/20261211_qwen3-vl-2b-n4000.md`](results/derender/20261211_qwen3-vl-2b-n4000.md). A debugging write-up: [`docs/chart-derendering-issue-and-fix.md`](docs/chart-derendering-issue-and-fix.md).

## Research and design

[`research/architecture-report.md`](research/architecture-report.md) reviews the 2025–2026 literature (FinDocMRE, AgentFinVQA, MultiFinRAG) and sets out the full architecture: layout parsing, chart derendering, dual text/image indexing, tool-based reasoning and verification. This repo covers Phase 0 (QA baseline harness) and Phase 3 (chart derendering).

## Not in this repo
- `annual-report.pdf`: The Goldman Sachs Group, Inc. 2025 Annual Report (public, from Goldman Sachs
  investor relations). Save it at the repo root; tests that need it are skipped without it.
- `checkpoints/`: LoRA adapters (~70 MB each); see `results/derender/` for how they were trained.

## Repository layout
```
annual-report.pdf            Goldman Sachs Annual Report 2025 (test document)
docintel/
  ingest.py                  page render, evidence crops, native text (page / region)
  scoring.py                 rule-based scorer: units (mn/bn), exact-at-printed-precision, ±tolerance, abstention
  backends.py                Ollama (GPU-enforced) + OpenAI-compatible backends
  baseline.py                zero-shot runner: full_page | crop | page_text | crop_text | tools | tools_noimg
  qa_tools.py                tools condition: charts -> data tables, tables -> year-labelled rows with
                             signed values, model writes arithmetic as CALC: <expr> and Python computes it
  decompose.py               multi-source questions ("Using A from the chart and B from the table, ..."):
                             one lookup per part on its own evidence, then a combining CALC call
  derender.py                chart->JSON table: schema, prompt, parser, cell-level P/R/F1 scorer
  chartgen.py                synthetic financial chart factory (8 chart types, exact gold tables;
                             --format pdf renders via a vector PDF, giving a text layer like real filings)
  chart_vector.py            deterministic derendering of vector PDF charts (bars/stacked/grouped/hbar/
                             lines/combo/pie/donut/waterfall): fill colours + legend swatches + text layer
                             + axis calibration
  chart_pipeline.py          region -> table: vector parse, else VLM grounded with the exact PDF text, else plain VLM
  eval_charts.py             compares plain / grounded / vector / hybrid strategies
  train_derender.py          Qwen3-VL LoRA SFT + eval (transformers + peft; runs on Colab)
data/goldman_2025/
  build_golden.py            source of truth for the golden set (derivations shown in code)
  golden.jsonl               generated; 65 items, verified=false until reviewed
  check_golden.py            checks golden answers against the PDF
data/charts_real/            real-chart derender eval set (4 GS charts, never trained on; with pdf/page/bbox)
data/synth_charts_pdf/       150 synthetic val charts as PDFs (text layer + drawings)
train/derender_colab.ipynb   Colab notebook: generate -> zero-shot eval -> LoRA -> eval (generated)
scripts/make_colab_notebook.py  writes the notebook + dist/colab_bundle.zip
tests/                       pytest for both scorers and the chart factory
results/<run>/               predictions.jsonl (audit records), summary.md/json
```

## Run the QA baseline
```
python data/goldman_2025/build_golden.py
python -m pytest -q tests
python -m docintel.baseline --model qwen3-vl:2b-instruct            # default: full_page crop page_text crop_text tools
python -m docintel.baseline --ids gs25-c-fin-ficc-2023 --conditions crop_text
```

QA accuracy on the 65 golden questions, `qwen3-vl:2b-instruct` (`results/qa/`):

| condition | all | chart | table | cross |
|---|---|---|---|---|
| full_page | 52% | 46% | 57% | 1/4 |
| crop | 77% | 68% | 86% | 2/4 |
| tools | **94%** | **96%** | **92%** | **4/4** |
| tools_noimg | 86% | 77% | 89% | **4/4** |

(tools / tools_noimg from `results/qa/20261214-215404_*`: raster line-chart digitizer plus question
decomposition. Other conditions from `20261212_golden65_*`.) Raster-chart questions: 5/5 under tools (were 1/5).
Cross questions are 4/4, but the decomposition was developed on those same 4 questions. What's left is mostly
spurious CALCs on lookup questions; see `docs/problems-and-fixes-log.md` §3.5, §3.6 and §4.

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
Line charts embedded as images go to `chart_raster` (gridline calibration + line tracking; the VLM only reads
the labels). Charts that neither parser can read with confidence fall back to the VLM.
Current results (`results/derender/strategies/summary.md`): vector → VLM hybrid 99.3% cell F1 on
synthetic, 82.9% on the 4 real charts. Giving the 2B VLM the PDF text made it worse; see
`docs/chart-derendering-issue-and-fix.md` §4.3.
