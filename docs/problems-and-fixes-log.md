# Problems and fixes log

**Project:** multimodal financial document intelligence (Goldman Sachs 2025 Annual Report)
**Covers:** 2 to 14 December 2026, commit `05b05e6` plus uncommitted work of 12 to 14 Dec (sections 3.4 to 3.6)
**Model used throughout:** `qwen3-vl:2b-instruct` unless stated otherwise

The chart work has a longer write-up in [`chart-derendering-issue-and-fix.md`](chart-derendering-issue-and-fix.md).
This file lists every problem we hit, across the whole project, and what we did about it.

---

## Where we are now

| What | Result |
|---|---|
| QA on 65 golden questions, best condition (`tools`) | **94%** (61/65); `tools_noimg` 86%; crop 77%, full page 52% |
| QA under `tools`: chart / table / cross | 96% / 92% / **4 of 4** |
| Raster line charts (image only), 2 real GS charts | every point within 2.5% of the printed values |
| Chart → table, vector parser, 150 synthetic PDF charts | 98.8% cell F1, 96% fully correct |
| Chart → table, hybrid (vector → VLM), 4 real GS charts | 82.9% cell F1, 3/4 fully correct |
| Tests | 76 passing |

---

## 1. Setup and infrastructure

| # | Problem | Cause | Fix |
|---|---|---|---|
| 1.1 | `qwen2.5vl:3b` took about 150 s per question | Its 6.7 GiB vision graph doesn't fit the 4 GB RTX 3050, so Ollama quietly ran it on the CPU | Switched to `qwen3-vl:2b-instruct` (2–7 s per question, fully on the GPU) |
| 1.2 | Runs could fall back to the CPU without warning | Ollama splits a model across CPU and GPU when VRAM is short | The Ollama backend checks where the model is loaded and raises `GPUPlacementError` unless it is 100% in VRAM. The baseline runner re-raises it instead of recording a failed answer |
| 1.3 | The plain `qwen3-vl:2b` tag returned no answers | It is a "thinking" model and used up the 384-token budget before writing the answer | Use the `-instruct` tag (with `think=False`) |
| 1.4 | Fine-tuning can't run locally | Qwen3-VL-2B in bf16 (~4.4 GB) doesn't fit in 4 GB | Training runs on Colab (T4). The local GPU is only for smoke tests and Ollama inference |
| 1.5 | Colab couldn't save notebooks | The first Google account's Drive is full. On the second account, Drive also refused to create new notebooks | Use the second account, run from the built-in Welcome notebook, upload the code bundle to session storage and start `scripts/run_colab.sh` with `nohup`. Outputs are downloaded from `/content/out` before the runtime is recycled |

---

## 2. Chart derendering (chart → data table)

### 2.1 The main problem: fine-tuning didn't carry over to real charts

| | Zero-shot | LoRA fine-tuned |
|---|---|---|
| Synthetic charts (150) | 68.2% cell F1 | **87.0%** |
| Real GS charts (4) | 66.7% | **56.1%** (worse) |

**Diagnosis, looking at each real chart:**
- The model read every printed number correctly in both runs. Reading digits was never the problem.
- *Firmwide Net Revenues* failed on **structure**: a total bar with a callout segment. The fine-tuned model
  called it a waterfall.
- *Common Stock Performance* failed on **estimating values by eye**: 280 vs a true 375. The synthetic line
  charts never grow 3.75× and never use a "$400" axis style, so fine-tuning learned priors that didn't fit.
- Four real charts are too few to measure a regression or a gain.

**Key observation:** three of the four real charts are vector graphics. Their bars, colours, legend swatches
and printed values are stored exactly in the PDF.

**Fix:** a deterministic vector parser, `docintel/chart_vector.py`, that reads charts straight from the PDF
drawings and text layer. The VLM is the fallback, mainly for charts embedded as images.
Real vector charts: **3/3 exact** (100% cell F1), against 2/3 for either VLM.

### 2.2 Bugs fixed while building the vector parser

Each was found by scoring against synthetic PDF charts with exact gold tables.

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 2.2.1 | A category came out as "As % of FICC and Equities Net Revenues" | The caption under the axis sat closer to the middle bar than the "2023" label | Drop text that is wide enough to cover two or more other labels (a caption) |
| 2.2.2 | Apple Card segment had no value | Its label `~$2.26` is printed beside the thin segment, not inside it | New rule: a numeric label just to the right of a segment belongs to it |
| 2.2.3 | Series named `series (0.461, …)` | That colour has no legend entry | If exactly one colour has no name, name it after the chart title |
| 2.2.4 | Line charts parsed as combo charts with constant values | Square line markers are filled rectangles and were taken for bars | Bars must stand on a common baseline at the floor of the plot, covering at least half of the bar positions |
| 2.2.5 | `"2013 2014 2015 2016 2017 2018"` read as one label | PyMuPDF merges text on the same line into one span | Read text with `page.get_texttrace()` (one entry per drawing operation), re-joining only kerning fragments |
| 2.2.6 | Rotated labels split ("North" / "America"); packed labels merged (`1.0x1.0x`) | Same as 2.2.5 | Same as 2.2.5 |
| 2.2.7 | Legend entries treated as categories (grouped bars) | Legends under the plot sit where category labels go | Exclude legend text from the category candidates |
| 2.2.8 | Year-named series ("2015", "2016") lost their names | Legend detection rejected numeric-looking text | Allow year-like text as legend labels |
| 2.2.9 | Waterfall rejected: first bar got the wrong category | Rows grouped with `round(y / 3)`, so y = 172.49 and 172.50 landed in different buckets | Group by distance to an anchor label (±2.5 pt). This also raised line charts from 83% to 87% fully correct |

Progress on 150 synthetic charts: 76.4% → 85.8% → 89.7% → 92.7% → 94.0% cell F1 (before pies and waterfalls).

### 2.3 Pies, donuts and waterfalls weren't handled

- **Problem:** the parser returned nothing for these types (0% on them).
- **Fix:**
  - Pies and donuts: wedge area gives the share; the printed % and name on each wedge's bisector give its label.
  - Waterfalls: follow the running total, so the sign of each step comes from the geometry, not the colour.
    If the bars don't connect, the parser returns `None`.
- **Result:**
  - Pies and donuts: 100% fully correct.
  - Waterfalls: 97% (dev set) and 89% (val set).
  - Every remaining waterfall miss has category labels that overlap in the image, and the parser refuses these on purpose.

### 2.4 Problems in our own synthetic data and scoring

| # | Problem | Cause | Fix |
|---|---|---|---|
| 2.4.1 | Synthetic charts couldn't test PDF-based methods | They were saved straight to PNG, with no text layer | `chartgen.py --format pdf` saves a vector PDF and renders it with PyMuPDF, the same path as real crops |
| 2.4.2 | **Synthetic waterfalls were drawn wrong** (gold tables were right) | Down bars used `bottom=run + s` (one step too low), and labels counted the step twice | Fixed both. **About 1/8 of the 4,000 LoRA training charts had these broken waterfalls** |
| 2.4.3 | VLM scored 0 on pies and horizontal bars | Its output layout, not its reading: one series per category with a single number each, while the scorer expects lists matched by name | `parse_table` folds that layout back into one series. Plain VLM: pies 0% → 96%, hbar 0% → 96.5% |

### 2.5 Giving the VLM the PDF text made it worse

- **Problem:** we expected the "grounded" prompt (image plus the exact PDF text) to beat the image alone. It
  didn't: 79.0% vs 82.8% on synthetic charts, and 61.7% vs 69.1% on real ones.
- **Cause:** the 2B model had the right numbers but put them in the wrong cells. For example, it filled the
  FICC series with the stack totals. Extra numbers such as totals and ticks confuse it.
- **Fix:** in the QA tools the fallback is now vector parse → **plain** VLM. Best pipeline: hybrid at
  99.3% (synthetic) and 82.9% (real).
- **Still open:** `chart_pipeline.derender` still lists `grounded` in its default order.

---

## 3. Question answering (QA)

### 3.1 Golden set too small to trust

- **Problem:** we started with 32 seed questions.
- **Fix:** grew the set to 65 questions covering:
  - chart, table, text and cross-modality questions
  - printed, derived, estimated and unanswerable answers
- Added `check_golden.py`, which checks every gold answer against the PDF text layer:
  - printed answers must appear in the evidence
  - every input of a derived answer must appear in the evidence
  - an unanswerable question's period must *not* appear
- Items stay `verified=false` until a human signs off.

### 3.2 The model reads pixels badly and does arithmetic in its head

- **Problem:** on full pages it scored 52%. Even on crops, derived answers were often off because of mental arithmetic.
- **Fix:** a `tools` condition (`docintel/qa_tools.py`):
  - charts become data tables (vector parser, else VLM)
  - tables become rows rebuilt from the PDF's own words
  - text regions are given as the exact PDF text
  - the model writes any calculation as `CALC: <expression>`, and a safe evaluator computes it (numbers and
    operators only, no names, exponents capped)
- **First result (night of 11–12 Dec):** 68%. Best on charts (77%) but **9 points behind crop (77%)**.

### 3.3 Why the tools condition was behind (found today)

We compared, question by question, the 11 that crop got right and tools got wrong:

| # | Problem | Example | Fix | Outcome |
|---|---|---|---|---|
| 3.3.1 | **Negatives in parentheses lost their sign** | `(1,113)` answered as `1113`; `(1,380)` answered as `1,544` | `normalize_negative`: `(1,113)` → `-1,113`, `$(997)` → `-$997`, `(17.4) %` → `-17.4%` | Fixed |
| 3.3.2 | **Wrong year column picked** | `ROE | 15.0% | 12.7% | 7.5%`: the model mixed up the columns | `structure_table`: every value names its column (`2025: 15.0%`) | Fixed |
| 3.3.3 | **Wrong segment** (the same row label appears under each segment) | "Provision for credit losses" appears 4 times in the segment table | Each row carries its section: `Platform Solutions / Provision for credit losses` | Fixed |
| 3.3.4 | **Model copied the table back** instead of answering, and ran out of tokens | Tax-rate and IB + IM questions | Tables with more than 20 data rows are cut to the rows whose label shares a word with the question (with an "N rows omitted" note; nothing is cut if nothing matches) | Fixed |
| 3.3.5 | Correct `CALC` thrown away by `CANNOT_DETERMINE` | `CALC: 17 - 38` then `ANSWER: CANNOT_DETERMINE` | **Proposed, then rejected:** letting CALC win would break an unanswerable question where the model writes `CALC: 22.87 - 23.05` then correctly abstains | Not needed: 3.3.2 fixed this question anyway (−21) |
| 3.3.6 | Image-only stock chart gives no data | No text layer and no drawings | Not fixed yet (raster chart support) | Open |
| 3.3.7 | Two-source questions get the wrong numbers | `CALC: 11.45 / 11.45` | Not fixed yet | Open |

Two bugs in the first version of `structure_table`, found by checking the output before running:
- The page heading "Year Ended December" was taken as a section name. Fix: ignore headings above the year header
  row and headings like "Year ended…", "in millions" or full sentences.
- Sections never closed, so "Pre-tax earnings" was labelled "Operating expenses / Pre-tax earnings".
  Fix: a `Total…` row closes a section only if its words include the section name. "Total operating expenses"
  closes "Operating expenses", but not the "Platform Solutions" block.

**Result after the fixes:**

| Condition | Before | After | Tables | Charts |
|---|---|---|---|---|
| tools | 68% | **78%** | 73% → **92%** | 77% → 77% |
| tools_noimg | 66% | 68% | 73% → 78% | 68% → 68% |

Under tools, 9 questions were fixed and 2 broke. Both are model mistakes, not bugs: one said the VaR value was
not visible, and one divided pre-tax earnings by itself. In tools_noimg, new mistakes such as answering 9348 as
`9.348` cancelled out most of the gains.

### 3.4 Cross-modality and text questions: units and growth rates (12 Dec)

| # | Problem | Fix | Outcome |
|---|---|---|---|
| 3.4.1 | The chart is in $bn and the segment table in $mn, so the model divided 14.89 by 16,679 | `build_context`: when a $mn table is mixed with $bn charts or text, the billions are multiplied by 1,000 and every block states its unit | 2 of 4 cross questions now right |
| 3.4.2 | "Net revenues in FICC were $14.52 billion, 9% higher than 2024": the model answered `14.52 * 1.09` | `text_facts`: each such sentence becomes labelled facts, with the value for the year and the change marked "a growth rate, not the value" | Text questions 0/2 → 2/2 |

Full run (`results/qa/20261212-175854_*`): **tools 78% → 86%**, tools_noimg 68% → 78%, tables 95%.

**Tried and reverted:** the 2 remaining cross failures use firm-wide "Total / Net revenues" (58,283) instead of the
segment row, which is right there and clearly labelled. Keeping only the rows that best match the question fixed
them, but would have dropped the "Total" row that `gs25-t-seg-gbm-share-2025` needs. Both cross questions also say
"total", so no row rule tells the cases apart without fitting to this question set. This is a model error on clean
evidence; the next step is decomposition (look up each part, then combine).

### 3.5 Raster charts: measured, not estimated (12 Dec)

**Problem:** the stock-performance and daily-VaR charts are embedded images: no text layer, no drawings. The
vector parser had nothing to read; the VLM guessed (e.g. 350 for a line that ends at 375; "0" for the VaR low).
1 of 5 such questions was right.

**Fix:** `docintel/chart_raster.py`. The VLM only reads the printed labels (y ticks, x labels, legend), which a
2B model does reliably; all positions are measured in pixels:
- evenly spaced horizontal gridlines + tick labels: an exact linear calibration. Labels are accepted only if
  they are an arithmetic sequence with one label per gridline.
- x positions from the axis tick marks (else the label blobs). Labels between vertical gridlines ("First
  Quarter") give the high / low / last value of each interval.
- series by hue. When the legend samples share one colour (solid / dotted / dashed), the lines are tracked
  jointly across the plot and named by their dash pattern (inked share of length) compared with the legend.

Bugs found while building it, each on the real stock chart:

| Problem | Fix |
|---|---|
| The dotted line's light anti-aliased pixels made a second "colour" | Colour classes by hue, not RGB; the legend decides whether series differ by colour or by dash style |
| A dash gap at the tick column gave a series the wrong line's value | Track lines across the whole plot instead of reading each tick column on its own |
| A run where two lines overlap pulled a track's slope off | On merged runs, keep the predicted position and don't update the slope |
| After two lines met, both trackers followed one line | Penalties for sharing a thin run and for leaving a nearby run unclaimed; then compare dash patterns after the lines separate and swap if needed |
| Slope fitted on one 8-px dash was too noisy to bridge the gap | Fit the slope over the last 40 columns |
| A two-line chart with no usable legend averaged both lines into one series | With several series and no usable legend, refuse |

**Prefer refusing to being wrong:** each tracked line is checked segment by segment against its legend style.
A solid line must be inked along nearly all of each segment, and a dashed or dotted line must not look like
another series' pattern on two or more segments. Bar and area fills (tall runs) are refused. A refusal falls back
to the VLM.

**Results:**
- Real stock chart: all 18 points within 2.5% of the printed table. Real VaR chart: high 115.8 and low 68.8;
  the VaR table says 116 and 69.
- 100 random synthetic line charts: 11 refused, 7% of points left out. Of the values returned, median error is
  0.2% of the axis range, 99.8% are within 3%, and 2 of 995 are wrong (both in same-colour charts with many
  crossings).
- Tried and reverted: a faster-growing search window after bends, and re-acquiring lost lines. Both made the real
  chart worse.

**QA (incomplete run):** the run was stopped at 63/65 tools questions (the system ran low on memory; tools_noimg
did not run). On those 63: **56 vs 54 before**. Raster questions went 1/5 → 4/5 (VaR peak and trough, GS 2025,
S&P 2022). Two went the other way. "Which series ended highest" was answered CANNOT_DETERMINE although the
table shows GS at 372, a model error. A vector-chart cross question fell into a repetition loop; its evidence
did not change, so this looks like run-to-run noise. The 2 questions not reached are unanswerable ones that were
correct before. Rerun to confirm.

Also: `chart_pipeline.derender` now defaults to vector → raster → plain (the grounded prompt is opt-in, 2.5).

**Full rerun (14 Dec, `results/qa/20261214-214130_*`):** `tools` **92% (60/65)**, `tools_noimg` **83% (54/65)**,
up from 86% / 78%. Raster questions 5/5 under `tools` (were 1/5). No question went from right to wrong; the two
losses in the cut-short run (CANNOT_DETERMINE on the leader question, the repetition loop) were run-to-run noise.

### 3.6 Cross questions: look up each part, then combine (14 Dec)

**Problem:** cross questions name two sources ("Using total financing net revenues for 2025 from the financing
chart and Global Banking & Markets net revenues for 2025 from the segment table, what percentage ..."). Given all
the evidence at once, the model took `Total / Net revenues` (58,283) instead of the segment row, even though both
rows were clearly labelled (2 questions), or looped repeating the evidence (1 question). 2/4 under `tools`,
1/4 under `tools_noimg`.

**Fix:** `docintel/decompose.py`, used under both tools conditions (`--no-decompose` turns it off):
1. The "Using A from the X and B from the Y, <ask>" clause is split into parts. Only questions naming two or
   more sources are split; these are exactly the 4 cross questions.
2. One lookup call per part, shown only the evidence of its source (chart / table / text). Tables are cut to the
   rows that share the most words with the part (`structure_table(focus=True)`), so the GBM lookup sees the two
   GBM rows and not the firm total. The unit decision ($bn → $mn) is still made over all the evidence, so the
   parts agree.
3. A final call sees only the looked-up values, named with the question's own words, and writes the CALC.
4. If a lookup returns no number, the question is asked in one call as before.

| # | Problem | Fix |
|---|---|---|
| 3.6.1 | Every lookup found the right number, but the model mostly ignored the `VALUE: name = number` format (`FICC: 2025 = $14.52 billion`), so all 4 fell back to the single call | Lenient parse: any line ending in `= number` or `: number`; a line with text after its number (a growth-rate fact) and ANSWER/CALC lines don't count; plus a one-line example in the lookup prompt |
| 3.6.2 | Values named `2025 = 11,450` lost what they were | Name each value with the part's wording from the question |
| 3.6.3 | With all three values right, the model inverted "percentage of combined A and B that came from C" | One more example in the tools prompt: `What percentage of A and B combined came from C? -> CALC: 2.5 / (12.0 + 8.4) * 100` |

**Results:** cross questions **4/4 under both conditions** (were 2/4 and 1/4). Caveat: the fix was developed on
these same 4 questions, so this is a dev-set number. Full rerun (`results/qa/20261214-215404_*`): `tools`
**94% (61/65)**, `tools_noimg` **86% (56/65)**; 8.2 s per cross question vs ~3.5 s (3 calls instead of 1).

**Side effects of the prompt change:** decoding is greedy, so the extra example line changed answers elsewhere.
Fixed 1 (leader question, no image); broke 3, none of them using the new phrasing:
- `awm-pbl-max` (no image): "which year" answered 2025 but with `CALC: 3.35 / 2.88`, and the CALC result replaced it.
- `stock-gs-2025` (no image): a made-up `* 1.75` (the run before had `(372 / 1.75) * 1.75`, which cancelled out).
- `var-end-ccy` (tools): `CALC: 17 - 38`, then CANNOT_DETERMINE; abstention wins by design (3.3).

All three are calculator-policy failures that this small model shows whenever the prompt shifts. Not tuned further
on the same 65 questions; see section 4.

---

## 4. Still open

| Problem | Why it matters | Next step |
|---|---|---|
| **Spurious CALC on lookup questions** | A "which year" or read-off question gets a made-up CALC whose result replaces the right answer (3.6) | When the question asks "which ...", keep a label answer over a CALC result; check against unanswerable items |
| **Answers shift with any prompt edit** | Greedy decoding: one example line flipped 4 unrelated answers (3.6) | Judge prompt changes on a larger set, or over several paraphrased prompts |
| Decomposition only for "Using A from X and B from Y" questions | Real users won't phrase it like the golden set | Let the model plan the parts, or detect multi-source questions from the evidence |
| Raster charts without gridlines, or same-colour lines with many crossings | The digitizer refuses (falls back to the VLM) | Calibrate from tick-label positions; better line tracking |
| Text questions: only 2 | Too few to judge | Add more text questions |
| `tools_noimg` errors with units and spurious division | The model divides or rescales when it shouldn't | Tighten the prompt examples; consider normalising `$` and units in the evidence |
| LoRA was trained on broken waterfalls | Generator bug 2.4.2 | Regenerate the data and retrain, if the fine-tuned path is kept |
| Only 4 real charts and 65 questions | Too small to separate small gains from noise | Add charts and questions from other filings |
| Overlapping category labels | The parser refuses some waterfalls | Split merged labels using bar positions |
| Golden set not human-verified | `verified=false` on all items | Manual review |

---

## 5. Lessons so far

1. **Look at each failure, not the average.** "Real F1 went down" was one structural ambiguity plus one
   estimation miss. "Tools is 9 points behind" was mostly sign and column mix-ups.
2. **Don't make the model recover what the PDF already stores exactly:** vector charts, table text, signs.
3. **How evidence is laid out matters as much as what it contains.** The same numbers, labelled with their
   year and section, took tables from 73% to 92%.
4. **More context isn't always better for a small model.** Grounding hurt chart extraction; long tables made it copy instead of answer.
5. **Check a fix against cases it could break.** The CALC-over-abstention rule looked right, until we found the unanswerable question it would have turned wrong.
6. **Prefer "I can't parse this" to a wrong answer.** The parser returns `None` and hands off to the VLM.
7. **Test synthetic data against reality.** The waterfall generator was silently drawing wrong charts.
