# Next-step plan: why accuracy is stuck and how to fix it

## Context

After two weeks the end-to-end pipeline scores **83% on questions that name their source** and **68% on
the same questions in natural wording**, which is the honest number. Each fix in
`docs/problems-and-fixes-log.md` (§3.3–3.10) gains 1–3 questions, prompt edits flip unrelated answers,
and progress feels slow. This plan finds *why* and sets the order of work.
Goals: a clear accuracy target on a held-out set, a working demo, and a portfolio write-up.
Time is open-ended, so each phase ends at a **decision point** instead of a deadline.

Written 15 Dec 2026. Status: Phase 0 done; Phase 1 done, no gain with the 2B model; Phase 2: qwen3.5:4b is the new default
(89% / 83%, 16 Dec). Phase 4B (retrieval): no change beat k = 3 BM25 (16 Dec). Phase 3 started 16 Dec: locked
Morgan Stanley test set built (201 items, not yet signed off); next: sign-off, then grow the GS dev set.

## Verdict

1. **The main cause of slow progress is a small 2B model, measured on a 65-question set whose noise
   (about ±4 questions) is as large as most fixes.** A missing tool is not the main cause.
2. **Formula subtools are worth doing early** (Phase 1): about half a day, work with the 2B model today,
   help any model later. They fix wrong-formula and wrong-scale errors. Expected gain about +3–5
   questions on natural wording, not a jump to 90%. They can't fix wrong inputs.
3. **Testing a bigger model (Phase 2) is the most important experiment.** It decides whether we keep
   patching around the 2B model or switch.

## Order of work

| phase | what | time |
|---|---|---|
| 0 | Commit the current work as the v1 baseline; `scripts/failure_report.py` | ½ day |
| 1 | Formula subtools inside `CALC` | ½ day |
| 2 | Bigger model: is it the model or the pipeline? | 1–2 days |
| 3 | Larger eval set with a locked held-out test split (runs alongside 2) | 2–4 days |
| 4 | Fix by bucket, in the order Phase 2 sets | open |
| 5 | Demo and write-up | 2–3 days |

## Diagnosis: where the 21 natural-wording misses come from

From `results/vanilla/20261215-135016_regions_*/predictions.jsonl`, each miss sorted into a bucket:

| bucket | count | examples |
|---|---|---|
| **Wrong calculation, evidence was there** | **10** | ROE "change in points" computed as % change (`100.0`); `(18390-18238)*1000` for a $mn change; share inverted (`102.2%`); `9640/35067` wrong rows; `5.5/3.78` for "which year" |
| Evidence not in the top 3 (retrieval) | 8 | comp & benefits, ROTE 2024, VaR interest rates, preferred dividends (cash-flow line picked) |
| Wrong value read / abstained / unanswerable answered | 3 | VaR trough 81.6; "which year" abstained; 2020 FICC answered with 2021 |

Four root causes, in order of impact:

1. **The answering model is the bottleneck.** The 2B model plans calculations badly, loops (11/65 replies
   had no ANSWER line), and flips answers when any prompt line changes. Most of the code since 3.9
   (answer rules, evidence gate, format repair, answer-type check, regex decomposition) patches the
   symptoms of a weak reasoner. We have never measured what a stronger model does with the *same* evidence.
2. **The eval can't separate signal from noise.** 65 questions, about ±4 questions (~6 pts) of run-to-run
   sensitivity, and every rule was tuned on those same 65. A real +3 gain looks like noise, and a
   tuned +5 may not generalise. So we can't tell whether a fix worked, which is why progress feels slow.
3. **Fixing questions one at a time.** Each log section patches 1–3 specific failures. Returns shrink, and
   the rules pile up.
4. **Retrieval for natural wording** (values@3 = 85%) is real but is only the second-largest bucket.

## Calculator: what the model has today

The model does have a calculator, but only as a **one-shot text convention, not a real tool**:

- The prompt (`docintel/vanilla/qa.py`, `SYSTEM` and `PROMPT`) tells the model never to do arithmetic itself
  and to write a line `CALC: <python expression>`.
- **After the model has finished**, `docintel/qa_tools.py:apply_calculator` evaluates the first valid CALC with
  `safe_eval` (numbers and operators only) and appends `ANSWER: <result>`.
- The model **never sees the result**. It can't check it ("102% for a share?"), fix it, or chain steps.
  There is no function calling: `backends.py` sends no `tools` to Ollama or the OpenAI-compatible API.
- The other "tools" (chart parsers, table structuring, text facts) are run by the pipeline before the model
  is called. The model doesn't choose them.

In all 10 calculation misses, Python's arithmetic was correct. The model **chose the wrong formula or the
wrong inputs**. Named formulas fix the first (Phase 1); a real tool loop lets the model see an implausible
result and correct it (Phase 4, with a bigger model). Neither fixes wrong inputs.

## Phase 0: Freeze and instrument (½ day)

- Commit the current uncommitted work (vanilla pipeline, natural set, tests, results) as the v1 baseline.
- Add `scripts/failure_report.py <run_dir> [<run_dir2>]`: the bucket table above for any run, plus
  right→wrong and wrong→right flips between two runs. It reads the fields already in `predictions.jsonl`
  (`values@k`, `calc`, `final`, `check`, `repaired`, `source`). From then on every run is diagnosed the
  same way.

**Done (15 Dec).** Baseline commit `3f93f79`; `scripts/failure_report.py` with `tests/test_failure_report.py`.
It reproduces the natural-wording buckets above (calc 10, retrieval 8, other 3). New finding: on the
**original wording, 9 of the 11 misses are calc** (2 retrieval), so wrong calculations are the largest bucket
on both sets. Several fit Phase 1 directly: ROE change in points computed as % change, CAGR given as a
fraction (`0.3028` for 30.28%), a share computed upside down (`11.45 / 11.4`). Others are wrong inputs
(tax rate, IB share, GBM share), which formulas won't fix. Across all runs, calc is also the largest bucket
of the first pages pipeline (23 of 37 misses).

## Phase 1: Formula subtools inside CALC (½ day)

Let `safe_eval` accept a short whitelist of named financial functions, with keyword arguments so the
order is explicit. The model writes them on the same `CALC:` line, so no tool-calling support is needed
and it works with the 2B model:

```
CALC: points_change(new=15.0, old=7.5)
CALC: share(part=14890, total=40130)
CALC: cagr(start=100, end=375.3, years=5)
```

| function | formula | result unit |
|---|---|---|
| `change(new, old)` | new − old | unit of the inputs |
| `pct_change(new, old)` | (new − old) / \|old\| × 100 | % |
| `points_change(new, old)` | new − old, for values that are percentages | percentage points |
| `share(part, total)` | part / total × 100 | % |
| `margin(earnings, revenue)` | earnings / revenue × 100 | % |
| `ratio(a, b)` | a / b | × |
| `cagr(start, end, years)` | ((end / start)^(1 / years) − 1) × 100 | % |
| `difference(a, b)` | a − b ("A excluding B"; added in the build because `change(new=, old=)` reads wrongly there) | unit of the inputs |
| `total(a, b, ...)` | a + b + ... | unit of the inputs |

**Result (15 Dec): no gain with qwen3-vl:2b. Formulas are off by default (`--formulas` turns them on)
and kept for testing bigger models.**

| version | original wording | natural wording |
|---|---|---|
| baseline (`20261215-134409`, `-135016`) | 83% | 68% |
| A. menu of all 9 functions in every prompt (`-194016`, `-194607`) | **58%** (2 fixed, 18 broken) | **43%** |
| B. lookups: plain prompt; calculations: one line naming the function the wording calls for (`-195344`, `-195939`) | 83% (3 fixed, 3 broken) | 63% (0 fixed, 3 broken) |

- **A failed on lookup questions.** Offered functions, the model called one on almost every lookup
  ("highest daily VaR" → `difference(115.8, 84.8)` = 31). Lookups fell from 38/42 to 28/42.
- **B kept lookups identical** (all 42 replies byte-for-byte the same as the baseline), but on calculation
  questions **the 2B model mostly ignored the hint**: a named function on about 6 of 23 questions, free
  arithmetic for the rest. The ROE question was told to use `points_change` and still got
  `(15.0 - 7.5) / 7.5 * 100`. When it used a function it sometimes filled in wrong values
  (`cagr(start=100, end=100, years=5)`).
- One pipeline fix found on the way and kept: a reply with a valid CALC but no ANSWER line on a calculation
  question is computed, not sent to format repair (repair had thrown away 3 correct CALCs in A). It changes
  nothing in the baseline runs (no repaired baseline reply had a valid CALC), so the default pipeline still
  reproduces 83% / 68%.
- Conclusion: confirms root cause 1. The formula choice can't be handed to this model, even when the
  function is named for it. Two attempts without gain, so by the working rules this bucket stops for the
  2B model. Next: Phase 2.

Built in `docintel/qa_tools.py` (`FORMULAS`, `FORMULA_DOCS`, `safe_eval`), `docintel/answer_check.py`
(`formula_hint`), `docintel/vanilla/qa.py` (`formulas=`). The hint maps all 22 calculation questions in both
sets to the intended function; the dividend payout ratio (printed) gets none.

- Each function fixes its own scale (no `* 100` twice, no fraction for a percent, no `* 1000`).
- The prompt lists the functions with one example each. Free arithmetic stays allowed as a fallback.
- A hint from the question wording: "percentage points" → `points_change`, "what percentage of" / "share"
  → `share`, "margin" → `margin`, "compound annual" → `cagr`. Reuse the wording detection in
  `docintel/answer_check.py` (`needs_calculation`).
- Keep the functions generic financial operations; don't shape them around the 65 questions.
- The evidence check (every CALC input must be in the evidence) must read numbers inside function calls.
- Tests: each function, keyword parsing, rejection of unknown names, and that the evidence check reads
  function arguments.
- **Measure:** both wordings, before/after with `failure_report.py`. Expected: 4–5 of the 10 calculation
  misses fixed (points vs %, inverted share, "excluding" as a difference, share of a sum, ×1000). Not
  fixed: wrong rows, wrong table, wrong value read, lost sign, calculating when it shouldn't.
  A prompt change can flip unrelated answers (§3.6), so judge on the whole set, not the 10.

## Phase 2: Is it the model or the pipeline? (1–2 days) ← most important

Run a **2 × 2 matrix** on both question sets: {model} × {evidence given by hand, evidence retrieved}, with
the Phase 1 prompt.

| | gold evidence (`docintel.baseline --conditions tools`) | retrieved (`docintel.vanilla eval --pipeline regions`) |
|---|---|---|
| qwen3-vl:2b (local) | 94% (exists; rerun with the current answer rules) | after Phase 1 |
| Qwen3-VL-4B bf16 or 8B AWQ (Colab T4, vLLM) | run | run |
| strong hosted VLM (one run, a ceiling) | run | run |

- Bigger models go through the existing `--backend openai --base-url` (`docintel/backends.py:OpenAICompatVLM`).
  On Colab: serve with vLLM and run the eval in the same runtime (reuse `scripts/run_colab.sh` and the bundle;
  include `cache/vanilla/` so the index isn't rebuilt). Check that vLLM supports Qwen3-VL and that the model
  fits a T4 (bf16 8B won't fit 16 GB: use 4B bf16 or 8B AWQ).
- Hosted ceiling: the report is public, so sending pages is fine, but **ask before spending on an API key**.
- Also run each model with the answer rules on and off (`--no-gate`) to see which rules still help.

**Decision point:**
- Bigger model ≥ 85% on natural wording with retrieved evidence → it becomes the default "quality" model and
  the 2B stays as "local mode". Phase 4 starts by removing rules that no longer help (4D).
- Bigger model still fails on calculations → the real tool loop (4A) comes first.
- Gold-evidence vs retrieved gap is the largest → retrieval (4B) comes first.

**First result (15 Dec): qwen3.5:4b, local.** It was already downloaded: 4.7B parameters, Q4_K_M, vision and
tool support, 3.05 GiB, 100% on the 4 GB GPU, `think=False`. Same pipeline and prompt as the 2B baseline;
only the model differs.

| | qwen3-vl:2b | **qwen3.5:4b** |
|---|---|---|
| original wording | 83%, 10 wrong numbers | **86%, 3 wrong** (7 fixed, 5 broken) |
| natural wording | 68%, 18 wrong numbers | **83%, 3 wrong** (10 fixed, **0 broken**) |
| calculation misses (natural) | 10 | **1** |
| retrieval misses (natural) | 8 | 7 (now the largest bucket) |
| s / question | 4.7 | 9.9 |

- The natural-wording gain (+10 questions, none broken) is well outside the ±4 noise band.
- The calculation bucket nearly disappears: ROE in points, the ×1000 change, inverted shares and
  "excluding" are all right, **with the plain prompt**. Root cause 1 confirmed: it was the model.
- The 4B model abstains instead of guessing: wrong numbers fell from 18 to 3. Most remaining misses are
  CANNOT_DETERMINE.
- Remaining misses, natural wording: 7 retrieval, 3 abstained with the evidence shown (cross questions),
  1 wrong. Original wording: format glitches from a prompt written for the 2B model: `CALC: -1380` then
  `ANSWER: CALC` on a lookup (the bare number is never used), `**CALC:**` in Markdown bold, and
  `max(...)` for "which year" (the value, not the year).
- **Format fixes (16 Dec):** Markdown labels (`**CALC:**`) are read, and a bare-number CALC is used when the
  ANSWER defers to it (`CALC: -1380` / `ANSWER: CALC`). Original wording 86% → **89%** (2 fixed, 0 broken,
  1 wrong number); natural wording unchanged at **83%** (identical replies). qwen3.5:4b is now the default
  model of `python -m docintel.vanilla` (`20261215-235647_*`, `20261216-001040_*`).
- Not yet run: `--formulas` with this model (a run was stopped at 20/65 when the machine ran low on memory),
  the gold-evidence column, the Colab and hosted models.

## Phase 3: Fix the measurement (2–4 days, runs alongside Phase 2)

- **New held-out test set from a second filing** (e.g. another bank's 2025 annual report or 10-K). Write the
  questions in natural wording only, with the same mix (chart / table / text / cross, printed / derived /
  unanswerable), using the `data/goldman_2025/build_golden.py` + `check_golden.py` pattern. Target about
  150 new questions. **Lock it:** run it only at the end of a phase, never while developing.
- Grow the dev set: the current 65 (both wordings) plus about 50 new GS questions.
- **Multiple acceptable evidence pages** per item (p. 96 / p. 244 copies) in the golden schema and in
  `docintel/vanilla/evaluate.py`, so copies stop counting as misses.
- Human sign-off on gold answers (`verified=true`), starting with the test set.
- **Noise rule:** a change is kept only if it wins by more than the noise band on dev (measure the band by
  running 2–3 prompt paraphrases of the current setup) and doesn't lose on test.

**Progress (16 Dec 2026).**

- Test set built: `data/morgan_stanley_2025/`, from Morgan Stanley's 2025 shareholder letter
  (16 pp.) and FY2025 Form 10-K (160 pp.).
  - 201 items: 46 from the letter, 155 from the 10-K.
  - By modality: chart 58 / table 112 / text 22 / cross 9.
  - By source: printed label 36 / table 84 / text 22 / derived 51 / unanswerable 8.
  - Natural wording only.
  - `check_golden.py`: 201/201 answers (or inputs) are printed in their evidence boxes, and every
    box is a region the index returns.
  - The PDFs are gitignored; the README has the download links.
- Golden schema: `inputs` (derived items carry their printed inputs), `alt_evidence` (copies of
  the same value elsewhere, counted by hit@k and region@k), and `split`. `evaluate.py` now loads
  the `check_golden.py` next to the golden file. Goldman runs are unchanged.
- Not run: only a 2-item plumbing check of the evaluator, which was deleted. The first real run
  happens at the end of the next phase.
- To do:
  - Human sign-off: add ids to `VERIFIED` in `build_golden.py`.
  - About 50 new GS dev questions.
  - Measure the noise band.

## Phase 4: Fix by bucket, not by question (order set by Phase 2)

- **4A. Real tool loop.** Add a `tools=` path to `docintel/backends.py` (Ollama `/api/chat` and
  OpenAI-compatible APIs both accept tool definitions) and a short loop in `docintel/vanilla/qa.py`: the model
  calls the Phase 1 functions as tools, sees the result with a sanity note ("share = 102%: a share above 100%
  usually means the operands are swapped"), and can correct itself before it writes ANSWER. Test with the
  bigger model first; keep the one-shot CALC as the fallback and compare on dev.
- **4B. Retrieval.** Iterate with `--retrieval-only` (seconds per run, no LLM). (1) A reranker over the
  top ~20 regions (a cross-encoder such as bge-reranker, or the answering model scoring relevance).
  (2) Abbreviation expansion (ROE, ROTE, AWM, VaR, EPS) from a glossary built from the document's own
  "(ROE)" definitions. Target values@3 ≥ 95% on natural wording.

  **Result (16 Dec), values@3 on the 61 answerable questions (original / natural; baseline 59 / 51):**

  | change | original | natural | note |
  |---|---|---|---|
  | table intro sentence in the table's search text | 61 | 49 | VaR tables become distinct, then outrank the VaR chart |
  | abbreviations defined in the document (116, e.g. ROTE, AWM) | 58 | 50 | "ROE" → "return on equity" pulls in paragraphs |
  | both | 60 | 52 | |
  | plural stemming | 59 | 51 | no effect; removed |
  | cross-encoder reranker `bge-reranker-base` over the top 10 / 20 / 30 | ≤ 58 | ≤ 48 | prefers prose; pushes tables down |
  | **more regions shown: k = 5 / 6 / 8** | 60 / **61** / 61 | 53 / **54** / 55 | no ranking change at all |

  Two kinds of change in a row without a gain, so by the working rules ranking work stops here. Intro and
  abbreviations are kept as opt-in options of `RegionIndex` (off). The one lever that helps is showing the
  4B model more regions; whether it *answers* better with k = 5–6 needs an answer run
  (`--k-regions 5`, `--k-regions 6`). Of the 7 natural-wording misses left at k = 6, one (`stock-leader`)
  is a metric artifact: a text answer whose gold box is an image chart; the table beside it holds the
  answer and the 4B model answers it correctly.

  **Answer run, k = 6, natural wording (`20261216-014814_regions-k6_*`, merged from 3 foreground chunks):
  78%, 7 wrong numbers**, against 83% and 3 wrong at k = 3. values@6 is 89% (85% at k = 3), but 2 fixed and
  5 broken: more regions distract the 4B model too (provision for credit losses read from another table,
  378 for −1,113; comp ratio from the wrong table). k stays 3. k = 5 and the original wording were not run:
  the direction is clear and three retrieval changes in a row gave no gain.

  **Conclusion for Phase 4B:** with this model, retrieval at k = 3 is as good as cheap changes make it.
  Every change measured since 15 Dec moved 2–5 questions, the size of the noise band on 65 questions,
  so the next step is Phase 3 (a larger question set with a locked test split): without it the remaining
  ideas (a finance-tuned reranker, a bigger model on Colab, the answering model picking regions) can't be
  told apart from noise.
- **4C. Multi-source questions without regex.** The model (bigger) lists the parts, and the existing
  per-part lookup in `docintel/decompose.py` runs on each.
- **4D. Remove rules that don't pay.** With the chosen model, turn off each of: format repair, answer-type
  check, evidence gate, lookup-CALC suppression, table slot. Keep only those that win on dev and don't lose
  on test. Fewer rules means less fragile.

Working rules for this phase:
- Don't add a rule for fewer than 3 failing questions.
- Each change gets a written hypothesis first ("should move N questions out of bucket X"), then
  `failure_report.py` before/after, then keep or revert, then a log entry.
- If two changes in a row don't beat the noise band, stop that bucket and move to the next one.

## Phase 5: Demo and write-up (2–3 days)

- Demo: a small Gradio/Streamlit app over the existing `ask` path. Upload a PDF, ask a question, see the
  answer, the cited page with the region highlighted, the evidence table, and the calculation.
- Write-up: the README leads with held-out test numbers, then the 2 × 2 model/evidence matrix, an ablation
  table (each module's gain), and a failure-bucket chart. Dev and test numbers are labelled separately.

## Files

- New: `scripts/failure_report.py`, `data/<second_filing>/build_golden.py`, the demo app (`app/`).
- Changed: `docintel/qa_tools.py` (`safe_eval` functions), `docintel/vanilla/qa.py` (prompt, tool loop),
  `docintel/answer_check.py` (function hints, evidence check of arguments), `docintel/backends.py` (tools),
  `docintel/vanilla/evaluate.py` (multiple evidence pages, split reporting),
  `docintel/vanilla/regions.py` (reranker, abbreviation expansion), `README.md`,
  `docs/problems-and-fixes-log.md`.
- Unchanged and reused: `chart_vector.py`, `chart_raster.py`, `qa_tools.py` evidence formatting.

## Verification

- `python -m pytest -q tests` stays green after every change.
- `python scripts/failure_report.py results/vanilla/20261215-135016_regions_*` reproduces the bucket
  counts above (10 / 8 / 3) before anything else is built.
- Each phase ends with `python -m docintel.vanilla eval --pipeline regions` on both question sets (and,
  from Phase 3 on, the locked test set), results in `results/vanilla/`, a `failure_report.py` comparison
  with the previous run, and a row added to the README table.
- Phase 2 is done when the 2 × 2 matrix is filled in and the decision point is recorded in the log.
