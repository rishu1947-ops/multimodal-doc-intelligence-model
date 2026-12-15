# Problems and fixes log

**Project:** multimodal financial document intelligence (Goldman Sachs 2025 Annual Report)
**Covers:** 2 to 15 December 2026, commit `05b05e6` plus uncommitted work of 12 to 15 Dec (sections 3.4 to 3.10)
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
| **End-to-end, regions pipeline** (system finds its own evidence) | **83%**; wrong number given on 10 of 65 (3.10) |
| End-to-end, same 65 questions reworded without naming their source | **68%**, 18 wrong; evidence in the top 3 for 85% |
| End-to-end, pages pipeline (reference) | markdown 43% (page hit@3 78%), text 37% (hit@3 74%) |
| Tests | 106 passing |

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

### 3.7 The system never had to find its evidence (14 Dec)

**Problem:** every golden item carries its evidence page and bbox, and every QA condition so far used them.
The tuned parts were measured with the hardest step (finding the evidence) done by hand, and there was no
way to ask a new question of a PDF.

**Decision:** build a plain end-to-end pipeline first (`docintel/vanilla/`), then add the tuned parts back
one at a time and measure each. Vanilla v0: one chunk per page (native text), BM25, the top 3 pages as text
plus the top page as an image, a generic prompt with CALC and a `SOURCE: page N` line. The gold page is used
only for scoring.

**Result** (`results/vanilla/20261214-222107_*`): **43% answers** (vs 94% for `tools` with hand-given
evidence), page hit@1 45%, hit@3 74%, 11.3 s per question. The 37 misses split evenly: 12 gold page not
retrieved, 12 made-up CALC, 13 wrong value read or abstained.

**Scoring caveat:** some values are printed on several pages (p. 244 repeats the segment table; p. 91,
238 and 240 repeat statement-of-earnings figures). A correct answer cited from such a page counts as a
wrong citation, and retrieval of it as a miss.

### 3.8 Markdown ingestion with pymupdf4llm (15 Dec)

**Idea:** LLMs read Markdown well, and we already saw that labelled table structure helps (3.3). Convert the
report to Markdown and keep charts and pictures as separate image files.

**Choosing the converter** (3 pages: the chart page 5, segment table 96, statement of earnings 160):

| | MarkItDown 0.1.10 | pymupdf4llm 2.2 |
|---|---|---|
| Statement of earnings | Pipe table, but dropped Professional fees 2025 (`1,770`) onto a stray line and split the table | Clean pipe table; some `<br>` noise and a mangled "Year Ended December" header |
| Chart page | Chart labels mixed into the body text of the neighbouring column | Chart found, heading kept, labels in a separate block |
| Charts / images saved | No | Yes, vector charts included (PNG crop of the plot; title and legend stay in the text) |

MarkItDown's PDF path is plain text extraction; it is built for Office and HTML files. We chose pymupdf4llm.

**Dependency problems:**
- pymupdf4llm needs PyMuPDF >= 1.25.4 from 0.0.18 on; we had 1.24.14. `pip` picked **pymupdf4llm 2.0, an
  empty release** (metadata only, no code) because it declares no requirements. 0.0.17, the last real release
  for 1.24, makes no tables and saves no chart images.
- Upgraded PyMuPDF to 2.2. Checked in a separate venv first: all 84 tests pass, and the vector parser gives the
  same scores (98.8% synthetic, 71.9% real); 156 estimated values shift by at most 0.0065%.
- PyMuPDF 2.2 extracts text with different whitespace (186 of 274 pages differ), so the text baseline was rerun
  under 2.2 to compare like with like.

**Result** (`results/vanilla/20261215-*`): see the README table. Markdown 43% vs text 37%; page hit@1 49% vs
45%, hit@3 78% vs 74%; wrong answers with a made-up CALC 17 vs 22. 9 fixed, 5 broken. Of the 5 broken, the two
where the gold page was shown are model errors: `(1,113)` answered as `1113` (sign lost; the tools condition
fixed this with `normalize_negative`), and a correct CALC followed by a loop of `CALC: 181.567` lines, where
the calculator takes the last CALC line.

**Noise:** the PyMuPDF upgrade alone (whitespace only, same retrieval) moved text mode from 43% to 37%
(0 fixed, 4 broken). Differences of about ±4 questions are within run-to-run sensitivity; the Markdown gain is
consistent in direction but about that size.

### 3.9 Regions instead of pages, the tools path on retrieved evidence, answer rules (15 Dec)

**Why the pages pipeline stalled at 43%:** even with the gold page ranked first it got 16 of 32 right. Given
three whole pages (~5,000 tokens), the 2B model read the wrong number. With hand-drawn evidence the tools path
(regions, structured tables, chart parsers, CALC) scored 94%, so the missing piece was finding regions.

**Regions** (`docintel/vanilla/regions.py`): pymupdf4llm's layout boxes become search units. Tables match the
hand-drawn boxes closely (p. 160: `[36,57,560,464]` vs `[34,55,562,470]`); paragraphs are one `text` box each.

| # | Problem | Fix |
|---|---|---|
| 3.9.1 | Charts are found as `picture` boxes of the plot only; the parsers need the title and legend | Merge the heading (or one short line) within 45 pt above and the captions/short lines within 25 pt below |
| 3.9.2 | The raster VaR chart (p. 139) was dropped: the "≥ 3 printed numbers" test meant to skip photos fails on an image with no text layer | Also accept pictures that are mostly white (≥ 50% near-white) with ≤ 64 colours and at least 120 × 80 pt. Photos are ≤ 24% white or ≥ 97 colours. All 7 charts found, boxes match the hand-drawn ones |
| 3.9.3 | On p. 261 a whole paragraph above the chart became its "title" | Only headings, captions or text boxes ≤ 25 pt tall are merged |
| 3.9.4 | A chart's title was reused as the heading of every later region on the page, so all regions "were" the chart | Headings already merged into a chart are skipped. A first fix (same column only) was wrong: sections run on into the next column (p. 96), and it cost 3 table hits |
| 3.9.5 | Tables lost to short MD&A paragraphs repeating the same phrases (gold table 5th) | If the question names exactly one kind ("... chart", "per the ... table", "statements of earnings"), search only that kind. **Caveat:** every golden question names its source, so this flatters our set |
| 3.9.6 | Long tables lost to short tables sharing the row labels (segment *assets* above segment *results*) | BM25 `b` = 0.3 for regions (0.75 for pages). Gold region in top 3: 55 / 58 / 59 / 55 of 65 for b = 0.75 / 0.5 / 0.3 / 0. Tuned on these questions |
| 3.9.7 | Cross question: one region per part picked the segment assets table | Two regions per part |

Retrieval, gold region in top 3: 85% → **91%** (charts 22/22). Page hit@1 49% → 77%.

**Answer rules** (`docintel/answer_check.py`, `qa_tools.apply_calculator`):
- The first CALC that contains arithmetic and evaluates is used, not the last (the junk loop in 3.8).
- Lookup questions (no growth / change / ratio / share / margin / CAGR / sum / formula wording) ignore a CALC
  unless the model's ANSWER defers to it. The rule catches all 20 derived questions; its 3 false alarms are
  printed ratios and an annotated CAGR, where it just doesn't suppress the CALC.
- **Evidence check:** a looked-up number must be in the evidence (signed, 1% tolerance, $bn ↔ $mn allowed);
  every CALC input must be in the evidence. A reply with no ANSWER line (a repetition loop) is not an answer.
  Failing answers are withheld as CANNOT_DETERMINE.
- Bug found in the first full run: CALC inputs were read with their operator as a sign (`13,559 - 8,056`
  → −8,056, "not in evidence"), which withheld 4 correct calculations. Inputs are now read unsigned.

**Result** (`results/vanilla/20261215-015716_regions_*`):

| | pages, markdown | regions |
|---|---|---|
| Correct | 43% | **74%** (charts 86%, tables 68%, cross 3/4) |
| Wrong number given | 37 / 65 | **9 / 65** |
| Right when it answers | 44% | **91%** |
| Page hit@1 / @3 | 49% / 78% | 77% / 95% |
| s / question | 12.2 | 14.6 |

The evidence check withheld 9 answers: 8 were wrong, 1 was right only because the scorer read a stray last
line. 63 of 65 ungated replies were identical to the run before the bug fix.

**Still wrong (9):** 5 percentage-scale CALCs (`0.214` for 21.4%, `750` for 7.5 points, a share computed the
wrong way round), 3 wrong values read, 1 cross question. Not retrieved: 3.

**Not rerun:** the `tools` baseline (94%) used the last-CALC rule; it has not been rerun with the new one.

### 3.10 Questions that don't name their source; row-level table search; format repair (15 Dec)

**Problem:** every golden question says where its answer is ("Per the segment operating results table, ...").
The region search leaned on that wording (the kind hint, 3.9.5), and real users won't give it.

**Natural-wording set** (`data/goldman_2025/build_natural.py` → `golden_natural.jsonl`): the same 65 items
(ids, answers, units, evidence), 59 questions reworded with no chart, table or statement named, some with the
abbreviations people use (EPS, ROE, AWM). The four unanswerable items were checked against every page: 2022 EPS,
2022 AWM net revenues, 2026 revenues and 2020 FICC financing are printed nowhere.

**New metric, `values@k`:** the gold box is among the k regions, or every number the answer needs is printed in
them (the answer for lookups; the recorded inputs, or the answer itself, for derived items). It credits copies:
p. 244 repeats p. 96, p. 95 prints the effective tax rate a derived question asks to compute. It does not credit
"$41.45 billion" for a question asked in $ millions, because the scorer doesn't either.

**Retrieval** (gold evidence in the top 3 regions, `values@3`):

| search | original wording | natural wording | natural, tables |
|---|---|---|---|
| 15 Dec: BM25 over whole regions (b = 0.3) + kind hint | 95% | **63%** | 22 / 37 |
| `nomic-embed-text` embeddings only | 68% | 32% | 2 / 37 |
| hybrid BM25 + embeddings (RRF) | 89% | 43% | 7 / 37 |
| best table always in the top 3 | 94% | 69% | 28 / 37 |
| tables searched row by row, b = 0.3 | 94% | 52% | 13 / 37 |
| tables searched row by row, b = 0.75 | 95% | 71% | 21 / 37 |
| **rows, b = 0.75, + table slot** (now the default) | **97%** | **85%** | **29 / 37** |

| # | Problem | Fix |
|---|---|---|
| 3.10.1 | Embeddings made it worse. Prose questions match prose paragraphs; there are 2,461 paragraphs and 231 tables, and a table of numbers embeds as one vague vector. Embeddings did help where expected (abbreviations, paraphrases), but far less than they cost | Not used. Stripping the numbers from tables before embedding: same on natural wording (32%) |
| 3.10.2 | Searched whole, a 40-row table is one long bag of words: it loses to short paragraphs repeating the same phrases | Each table row with numbers is a search unit (page header + table heading + section label + row label + column header); a table scores as its best row. Units are short, so the usual b = 0.75 fits |
| 3.10.3 | Even then, prose questions put MD&A paragraphs above the table holding the figure | If a question names no kind and no table made the top 3, the best table in the top 10 replaces the lowest paragraph |
| 3.10.4 | First version of the slot evicted the p. 139 VaR chart and took tables ranked ~200th | The slot replaces only a paragraph, never a chart, and only for a table in the top 10 |
| 3.10.5 | The column-header row ("$ in millions 2025 2024") became a search unit (years count as numbers) | Skipped |

`--units regions` reproduces the 15 Dec search.

**Answers.** Search found far more evidence for natural questions (63% → 85%) but answers rose only 55% → 58%.
11 replies had no ANSWER line, 8 of them a sentence repeated up to the 384-token limit ("The ROE for 2025 was
15.0%." × 30), the rest prose ("The answer is $13.43 billion."). The value was usually right; the evidence check
withheld it. With original wording this happened 4 times.

**Format repair** (`answer_check.repair_prompt`, `parse_repair`, `restates`): a reply with no ANSWER line gets one
follow-up call with only the question and the draft, cut where the repetition starts, asking for the answer
value. Four versions:

| version | natural: right / wrong among the 11 repaired | why it changed |
|---|---|---|
| 1. CALC / ANSWER / SOURCE lines | 4 / 5 | Invented calculations the draft never made (`58.28 - 2.26` for a draft saying 2.26) |
| 2. ANSWER / SOURCE "as the draft states it" | 3 / 7 | Copied whole sentences; the first number read was the year ("ROE for 2025 was ...") |
| 3. "only the value, not a sentence" | 0 / 0 | Right values ("15.0%", "$2.26 billion"), but without the `ANSWER:` prefix, so all rejected |
| **4. as 3, first line read as the answer** | **6 / 3** | |

Guards kept: a repaired number must be in the draft (`restates`), a repaired answer longer than 8 words is
dropped, and the evidence check runs after. The 3 wrong ones restate wrong drafts (VaR trough 81.6, preferred
dividends −4,189 from a cash flow line, "S&P 500 Financials" as the best performer): wrong before, but hidden.
A sentence-splitting bug was caught by the tests on the way: "15.0" was split at the decimal point.

**Answer type** (`answer_check.answer_type_ok`, every reply): "which year" must be answered with a year, other
"which ..." questions with a name. Checked offline first: it rejects no gold answer and no correct prediction in
any run. In the final runs it withheld one wrong answer (3350 for "which year").

**Result** (`results/vanilla/20261215-124610_*`, `-125159_*`, `-125714_*`, `-134409_*`, `-135016_*`):

| | original wording | natural wording |
|---|---|---|
| 15 Dec pipeline (whole regions, no repair) | 74%, 9 wrong | 55%, 18 wrong |
| + row search and table slot | 80%, 10 wrong | 58%, 15 wrong |
| **+ format repair and answer type** | **83%, 10 wrong** | **68%, 18 wrong** |
| evidence in the top 3 (`values@3`) | 97% | 85% |

**What's left on natural wording (21 misses):** 8 with the evidence not in the top 3. 13 with it there:
- mixed evidence leads the model to the wrong number: a table on p. 244 next to the AWM chart gave 16.316 for
  durable revenues; the 2024 column instead of 2025; the 2021 value for an unanswerable 2020 question
- 5 calculations with wrong inputs or scale (`152000` for a $ mn change, `100.0` for a points change)
- 3 cross questions without "Using A from X and B from Y" wording, so they aren't split into parts (3.6);
  cross is 1 of 4
- the restated wrong drafts above

**Caveats:** the row units, b, the slot, its window of 10, the repair prompt and the answer-type rule were all
chosen while looking at these 65 questions (both wordings). Run-to-run sensitivity is about ±4 questions.
The natural set is a rewording of the same questions, not new ones.

### 3.11 Named formulas for the calculator (15 Dec, evening)

**Why:** a failure report over the latest runs (`scripts/failure_report.py`) showed wrong calculations as the
largest bucket on both wordings (9 of 11 misses, 10 of 21), with the arithmetic itself always right: the model
chose the wrong formula or inputs. Plan in `docs/next-steps-plan.md`, Phase 1.

**Built:** `qa_tools.FORMULAS`: `change`, `pct_change`, `points_change`, `share`, `margin`, `ratio`, `cagr`,
`difference`, `total`, with keyword arguments, callable on the CALC line. Each fixes its own scale; a `%` inside
a formula call is read as printed (`points_change(new=15.0%, old=7.5%)` = 7.5). `answer_check.formula_hint`
maps generic wording ("percentage points", "compound annual", "percentage of", "excluding", ...) to one formula.

| | original | natural |
|---|---|---|
| baseline | 83% | 68% |
| all 9 formulas listed in every prompt | 58% | 43% |
| plain prompt for lookups; one named formula for calculation questions | 83% (3 fixed, 3 broken) | 63% (0 fixed, 3 broken) |

- Listed in every prompt, the formulas were called on lookups ("highest daily VaR" → `difference(115.8, 84.8)`).
- Named one at a time, the 2B model mostly ignored them (about 6 of 23 calculation questions used one). Told
  to use `points_change`, it still wrote `(15.0 - 7.5) / 7.5 * 100`.
- Kept: a valid CALC with no ANSWER line on a calculation question is computed, not sent to format repair
  (repair had dropped 3 correct CALCs). No effect on the baseline runs.
- **Decision:** formulas off by default (`--formulas`), kept for bigger models. The formula choice can't be
  handed to the 2B model even when the formula is named for it.

### 3.12 A bigger answering model: qwen3.5:4b (15–16 Dec)

**Problem:** 3.3–3.11 kept patching the 2B model's mistakes, and 3.11 showed it can't follow even a one-line
formula hint. Was the remaining error the pipeline or the model?

**Test:** `qwen3.5:4b` (4.7B, Q4_K_M, vision + tools, already downloaded) fits fully on the 4 GB GPU (3.05 GiB)
with `think=False`. Same pipeline and prompt, only the model changed.

| | qwen3-vl:2b | qwen3.5:4b |
|---|---|---|
| original wording | 83%, 10 wrong | 86%, 3 wrong → **89%, 1 wrong** after the format fixes below |
| natural wording | 68%, 18 wrong | **83%, 3 wrong** (10 fixed, 0 broken) |
| s / question (median) | 4.2–4.6 | 9.7–10.9 |

Calculation misses on natural wording fell from 10 to 1 with the plain prompt. The 4B model abstains rather
than guess, so wrong numbers dropped most.

| # | Problem (new with the 4B model) | Fix |
|---|---|---|
| 3.12.1 | `**CALC:** min(...)` / `**ANSWER:** CALC`: Markdown bold hid the labels | `qa_tools.normalize_labels` strips emphasis around CALC / ANSWER / SOURCE only (`**` inside an expression is a power) |
| 3.12.2 | `CALC: -1380` then `ANSWER: CALC` on a lookup: the bare number was never used, the answer was "CALC" | A bare-number CALC is used when the ANSWER defers to it and no CALC line has arithmetic |

**Decision:** qwen3.5:4b is the default model of `python -m docintel.vanilla`. Left: 7 of 11 natural-wording
misses are retrieval, 3 are abstentions on cross questions with the evidence shown.

### 3.13 Retrieval for natural wording: ranking changes didn't help (16 Dec)

**Problem:** with qwen3.5:4b, 7 of 11 natural-wording misses had the evidence outside the top 3 regions.
Measured with values@3 on the 61 answerable questions (original / natural), baseline 59 / 51.

| # | Problem | Tried | Result |
|---|---|---|---|
| 3.13.1 | The three VaR tables on p. 139 have no title and identical rows ("Categories Interest rates $ in millions 2025 2024") | The sentence introducing a table ("The table below presents our average daily VaR.", found for 204 of 231 tables) in its search text | 61 / 49: the VaR tables become distinct, but now outrank the VaR chart (peak, trough) |
| 3.13.2 | The question says "AWM", the table "Asset & Wealth Management"; the question spells out ROTE, the row says "ROTE" | Abbreviations the document defines (Schwartz–Hearst, 116 found), matched both ways | 58 / 50: "ROE" → "return on equity" pulls in many paragraphs |
| 3.13.3 | "revenue" vs "revenues" | Plural stemming | 59 / 51, no change; removed |
| 3.13.4 | Bag-of-words ranking | Cross-encoder reranker `BAAI/bge-reranker-base` over the BM25 top 10 / 20 / 30 (tables as full text or as title + intro + row labels; with and without the table slot) | At best 58 / 48: a general web-trained reranker prefers prose and pushes tables down |

Each word-level change fixed some questions and broke others; the reranker was worse throughout. Kept as
opt-in options (`RegionIndex(intro=..., abbreviations=...)`, off). **What does help:** showing more regions.
values@k for k = 3 / 5 / 6 / 8 is 59 / 60 / 61 / 61 and 51 / 53 / 54 / 55. The 2B model got worse with more
evidence (3.9); the 4B model may not.

**Answer run with k = 6 (natural wording):** 78% and 7 wrong numbers, against 83% and 3 wrong at k = 3
(2 fixed, 5 broken). The evidence is there more often, but the extra regions lead the 4B model to the wrong
table too (provision for credit losses 378 instead of −1,113). k stays 3.

Runs on this machine: Ollama and eval runs started as Claude Code background jobs were twice stopped for low
system memory. The Ollama desktop app plus evals in foreground chunks of ~22 questions (under 4 min each,
merged afterwards) worked.

---

## 4. Still open

| Problem | Why it matters | Next step |
|---|---|---|
| **Results are dev-set numbers** | Kind hint, BM25 b, answer rules were chosen looking at the same 65 questions | Grow the set (200–300, a second filing) and keep a held-out test split |
| Percentage scale in CALC | 5 of 9 remaining wrong answers: fraction vs percent, or ×100 twice | For a % question, flag a CALC result outside the plausible range; add a `* 100` example |
| Natural wording: 68% vs 83% | Evidence not in the top 3 for 10 of 65; with it there, mixed evidence (chart + table + paragraph) still leads to wrong numbers (13 misses) | A reranker over the top ~20 (cross-encoder or the answering model); an embedding model trained on tables; show the model fewer, better regions |
| Wrong drafts surface through repair | 3 of 11 repaired answers restate a wrong draft | Second opinion on repaired answers (re-ask with only the region the draft cites) |
| Duplicate tables (10-K repeats p. 96 on p. 244) | Right answers from the copy are scored as retrieval misses | Accept every region holding the same printed value |
| Golden set has one evidence page per item | Values printed on several pages make hit@k and cite undercount | Record every page where a printed value appears as acceptable evidence |
| Spurious CALC on lookup questions | Addressed in 3.9 (CALC ignored on lookup questions); not yet applied to the `tools` baseline runner | Rerun the baseline |
| **Answers shift with any prompt edit** | Greedy decoding: one example line flipped 4 unrelated answers (3.6) | Judge prompt changes on a larger set, or over several paraphrased prompts |
| Decomposition only for "Using A from X and B from Y" questions | Natural wording: cross questions 1 of 4 (3.10) | Let the model plan the parts, or detect multi-source questions from the evidence |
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
