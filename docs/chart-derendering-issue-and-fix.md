# Chart derendering: what went wrong and how we fixed it

**Date:** 11 December 2026
**Scope:** turning a chart in a financial PDF into its underlying data table (chart → JSON), the
"Chart Understanding Module" in [`research/architecture-report.md`](../research/architecture-report.md) §3.2.

---

## 1. Summary

We fine-tuned a vision-language model (Qwen3-VL-2B, LoRA) on 4,000 synthetic charts. It improved
a lot on synthetic charts but **did not improve on real charts from the Goldman Sachs 2025 Annual
Report, and scored slightly lower** (66.7% → 56.1% cell F1).

The fix was not more training. Most charts in digital filings are **vector graphics**: the bars,
lines and printed numbers are stored in the PDF itself. We built a deterministic parser
(`docintel/chart_vector.py`) that reads them directly from the PDF.

| | Real GS vector charts (3) | Synthetic PDF charts, all 8 types (150) |
|---|---|---|
| Zero-shot VLM | 88.9% cell F1, 2/3 fully correct | — |
| Fine-tuned VLM | 87.0% cell F1, 2/3 fully correct | — |
| **Vector parser (no model)** | **100% cell F1, 3/3 fully correct** | **98.8% cell F1, 96% fully correct** |

The vector parser needs no GPU, runs in milliseconds and is exact when it applies. The VLM is still
used for the cases it can't handle, mainly charts embedded as images.

*Update 12 December 2026:* the parser now also handles pies, donuts and waterfalls (section 3.5), and
the plain vs grounded vs hybrid comparison is in section 4.3. Giving the small VLM the PDF text
**did not help**; the best pipeline is vector parse first, plain VLM as fallback.

---

## 2. The issue

### 2.1 What we did

1. Built a synthetic chart factory (`docintel/chartgen.py`): 8 chart types in annual-report style,
   each with its exact data table as the label.
2. Measured zero-shot Qwen3-VL-2B-Instruct on 150 held-out synthetic charts and 4 real charts cropped
   from the GS 2025 Annual Report (never used for training).
3. LoRA fine-tuned it on Colab (T4, fp16, 4,000 charts, 1 epoch, ~44 min).
4. Measured again.

**Metric:** cell-level F1 over the extracted table. A cell is correct within 1% of a printed label, or
within 5% for values that must be estimated from the axis. Series are matched by name, so mixing up
legend entries counts as wrong.

### 2.2 Results

| Eval set | Zero-shot cell F1 | Fine-tuned cell F1 | Fully correct charts (zero-shot → fine-tuned) |
|---|---|---|---|
| Synthetic, 150 charts | 68.2% | **87.0%** | 42% → 74% |
| Real GS charts, 4 | 66.7% | **56.1%** | 50% → 50% |

The fine-tune clearly learned the synthetic distribution, but the gain didn't carry over to real charts.

### 2.3 Diagnosis: chart by chart

Averages hid what was happening, so we looked at each real chart:

| Real chart | Kind | Zero-shot | Fine-tuned | What actually went wrong |
|---|---|---|---|---|
| Financing Net Revenues in FICC and Equities (p5) | Stacked bars, printed labels | Perfect | Perfect | Nothing |
| More Durable Revenues Across AWM (p7) | Stacked bars, printed labels | Perfect | Perfect | Nothing |
| Firmwide Net Revenues (p5) | Bar with a callout segment | 0 | 0 | **Structure.** The model read every number correctly but organised them differently from the gold table. The fine-tuned model called it a waterfall `[36.55, 60.54, -2.26]` |
| Common Stock Performance (p261) | Line chart, no labels (image) | 38.9% | 16.7% | **Estimation.** It undershot the GS line (280 vs 375 at Dec-25) and flattened the S&P lines to 100 |

Conclusions:

1. **Reading printed numbers was never the problem.** Both models read every printed label correctly.
2. The two failures were **(a) an unusual chart structure** and **(b) estimating values by eye**, a known
   weakness of VLMs (FinDocMRE reports <40% accuracy on chart estimation even for frontier models).
3. **Training on synthetic data alone made estimation on the real line chart worse.** The synthetic
   line charts rarely grow 3.75×, and none used the "$400" axis style, so the model learned priors
   that didn't fit the real chart.
4. **Four real charts cannot measure a regression or a gain.** This is a measurement problem as well.

### 2.4 The key observation

Three of the four real charts are **vector graphics**, not images. Inspecting page 5 with PyMuPDF
showed that each bar is a filled rectangle with an exact colour, each legend entry has a small swatch
square in the same colour, and every printed value (`$2.01`, `$4.02`, …) is real text with exact
coordinates:

```
f [399, 534, 423, 570] fill=(0.120, 0.183, 0.372)   <- FICC segment, 2022
f [399, 569, 423, 622] fill=(0.461, 0.569, 0.698)   <- Equities segment, 2022
f [349, 673, 354, 678] fill=(0.120, 0.183, 0.372)   <- legend swatch next to "FICC financing"
```

So the data didn't need to be *seen*: it can be *read*. Asking a 2B-parameter model to re-read
digits from pixels throws away exact information the PDF already contains. The architecture report
already said "use native PDF text wherever it exists".

---

## 3. The fix

### 3.1 Strategy

Use the cheapest exact method that works, in this order (`docintel/chart_pipeline.py`):

1. **Vector parse** (`chart_vector.py`): deterministic and exact, no model.
2. **Grounded VLM:** the model sees the image *plus* the exact text printed in the chart, with
   positions. Its job shrinks from reading digits to assigning given numbers to series and categories.
   *Measured in section 4.3: with the 2B model this is worse than the plain prompt, so it should not be
   the default fallback.*
3. **Plain VLM:** image only, for raster charts that have no text layer.

### 3.2 How the vector parser works

| Step | Source in the PDF | Rule |
|---|---|---|
| Legend | Small filled squares, or short line strokes, with text right next to them | colour → series name |
| Bars | Filled rectangles that stand on a common baseline at the bottom of the plot | Rectangles at the same position form one stack. Orientation comes from whether they share a bottom edge (vertical) or a left edge (horizontal) |
| Categories | Text in the first band under the baseline (or left of horizontal bars) | Each stack takes the nearest category label |
| Values: printed | Numeric text inside a segment, just above a lone bar, or just beside a segment (callouts) | Taken verbatim. A label above a *stacked* bar is its total, so it is not used as a segment value |
| Values: not printed | Tick labels on the value axis | Fit `value = a·y + b` on the tick positions (rejected if not linear), then measure bar ends or line vertices |
| Lines | Stroked polylines with ≥ 3 points spanning ≥ 30% of the chart width | For each category, take the nearest vertex. Use a printed label just above it if there is one, otherwise the calibrated axis |
| Combo charts | Bars + lines | Lines use the right-hand axis ticks |
| Title / unit | Largest text above the plot, plus a `($bn)`-style unit | |
| Pies / donuts | Filled paths with curves that together tile a disk or ring | Share = wedge area / total area. The wedge centroid lies on its bisector; the printed % and the name on that bisector belong to it (or the name comes from the legend colour). No printed % → measured share |
| Waterfalls | One bar per category; first, last (and subtotals) on the floor, the rest floating | Follow the running total: an up step starts at its bottom edge, a down step at its top edge, so the sign comes from geometry, not colour. If any bar fails to connect to the previous one → `None`. Totals use their label or `cal(top)`; steps use their label or `cal(top) − cal(bottom)`. Steps too small to draw a visible bar (< 0.8 pt tall) are kept when they are as wide as the other bars |

It returns `None` for anything it doesn't recognise (e.g. images, overlapping labels), so the pipeline falls
back to the VLM instead of guessing.

### 3.3 Bugs found and fixed while building it

Each problem was found by scoring against the 150 synthetic PDF charts (exact gold tables), and
then checked on the real charts.

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | Financing chart: the 2023 category came out as "As % of FICC and Equities Net Revenues" | The caption under the x-axis sits closer to the middle bar than the "2023" label does | Treat text whose width covers the centres of two or more other labels as a caption and drop it |
| 2 | Firmwide chart: the Apple Card segment had no value | Its label `~$2.26` is printed *beside* the thin segment, not inside it | Added a rule for a numeric label just right of a segment |
| 3 | Firmwide chart: the main series was named `series (0.461, …)` | That colour has no legend entry | If exactly one colour is unnamed, name it after the chart title |
| 4 | Line charts parsed as "combo" with constant values | Square line markers are filled rectangles, so they were taken for bars | Bars must sit on a common baseline that is the floor of the plot, covering at least half of the bar positions |
| 5 | Categories like `"2013 2014 2015 2016 2017 2018"` as **one** label | PyMuPDF merges text on the same line into one span and inserts filler spaces, so splitting by gaps fails | Read text with `page.get_texttrace()`, which returns **one entry per text-drawing operation**. Charts draw each label separately. Only kerning fragments (consecutive, same baseline, touching) are re-joined |
| 6 | Rotated labels split ("North" / "America") or packed labels merged (`1.0x1.0x1.0x`) | Same as 5 | Same as 5 |
| 7 | Grouped bars: legend entries ("Asset management", …) treated as categories | Legends placed under the plot sit in the category band | Exclude text identified as legend labels from category candidates |
| 8 | Grouped bars with year series ("2015", "2016") lost their series names | Legend detection rejected numeric-looking text | Allow year-like text as legend labels |
| 9 | Waterfall rejected: first bar got the wrong category | Label rows were grouped by `round(y / 3)`; labels at y0 = 172.49 and 172.50 fell in different buckets | Group rows by distance to an anchor label (±2.5 pt). Also applied to line-chart categories (line charts 83% → 87% fully correct on the 300-chart dev set) |

**Progress on the 150 synthetic PDF charts** (all types, pies and waterfalls counted as failures):

| After fix | Cell F1 | Fully correct |
|---|---|---|
| First version | 76.4% | 63% |
| #4 (markers ≠ bars) | 85.8% | 68% |
| #4b (baseline must be the plot floor) + split attempt | 89.7% | 70% |
| #5/#6 (`get_texttrace`) + #7 | 92.7% | 78% |
| #1 (width-based captions) + #8 | **94.0%** | **80%** |

### 3.4 Making synthetic data look like real filings

Before, synthetic charts were saved straight to PNG, so they had no text layer and none of the
structure of a real PDF. `chartgen.py --format pdf` now saves each chart as a **vector PDF** (TrueType
fonts, so the text is extractable) and rasterizes it with PyMuPDF. That is the same renderer used for
real crops. The random stream is unchanged, so `--format png` still reproduces the original training set.
The PDF version is what lets the vector parser and the grounded prompt be tested with exact gold tables.

### 3.5 Pies, waterfalls, and two bugs in the synthetic data (12 December 2026)

Built on a separate 300-chart dev set (seed 42), then checked on the 150 val charts, so the val set
was not used for tuning.

| Type | Dev set (300) | Val set (150) |
|---|---|---|
| Pie / donut | 0% → **100%** fully correct (19/19) | 0% → **100%** (16/16) |
| Waterfall | 0% → **97%** (30/31) | 0% → **89%** (8/9) |

Every remaining waterfall miss is a chart whose category labels **overlap in the image**
(e.g. "FY25Automotive"), so one text object covers two bars. The parser refuses these on purpose.
Scores for all other types are unchanged chart by chart.

Two problems were found along the way that affected earlier numbers:

1. **The synthetic waterfall generator drew wrong charts.** (a) Negative steps used
   `ax.bar(i, s, bottom=run + s)`: a negative height from an already lowered bottom, so each down bar sat
   one step too low. (b) Data labels were anchored at `start + sum(steps[:i]) + …`, counting the step
   twice, so they sat too high and matplotlib dropped those outside the plot. The gold tables were
   right; the pictures were not. This affected every synthetic waterfall, **including about 1/8 of the
   4,000 charts used for the LoRA run in section 2**. Both are fixed; the random stream is unchanged, so
   regenerated charts keep the same gold tables.
2. **The VLM's pie and hbar scores were 0 because of the output layout, not reading.** The 2B model
   often writes a single-series chart as one series per category with one scalar each
   (`{"name": "Equities", "values": 52}`). The scorer matches series by name and expects lists. That
   layout has only one reading, so `parse_table` now folds it back into one series when every series is a
   scalar and the names are the x labels. Plain VLM, synthetic: pies 0% → 96% cell F1, hbar 0% → 96.5%.
   *The section 2 numbers were scored before this fix and are probably understated for zero-shot.*

---

## 4. Results

### 4.1 Vector parser, by chart type (150 synthetic PDF charts)

| Type | n | Parsed | Cell F1 | Fully correct |
|---|---|---|---|---|
| bar | 31 | 100% | 98.0% | 97% |
| stacked_bar | 25 | 100% | 100% | 100% |
| grouped_bar | 18 | 100% | 100% | 100% |
| hbar | 10 | 100% | 100% | 100% |
| line | 25 | 96% | 98.4% | 96% |
| combo (bar + line, dual axis) | 16 | 100% | 98.0% | 81% |
| pie / donut | 16 | 100% | 100% | 100% |
| waterfall | 9 | 89% | 93.2% | 89% |
| **All** | **150** | **99%** | **98.8%** | **96%** |
| Charts with printed labels | 99 | 99% | 99.1% | 98% |
| Charts needing axis estimates | 51 | 98% | 98.3% | 92% |

Before pies and waterfalls were added: 83% parsed, 94.0% cell F1, 80% fully correct.

For comparison, the fine-tuned VLM on the same kind of charts: 87.0% cell F1, 74% fully correct.

### 4.2 Real GS charts

| Chart | Zero-shot VLM | Fine-tuned VLM | Vector parser |
|---|---|---|---|
| Financing (stacked) | 1.0 | 1.0 | **1.0** |
| AWM durable (stacked) | 1.0 | 1.0 | **1.0** |
| Firmwide (bar + callout) | 0.0 | 0.0 | **1.0** |
| Stock performance (image) | 0.39 | 0.17 | not applicable → VLM |

### 4.3 Plain vs grounded vs hybrid VLM

`python -m docintel.eval_charts`, `qwen3-vl:2b-instruct` (zero-shot, Ollama Q4 on the local RTX 3050),
corrected val set and parser. Full tables: `results/derender/strategies/summary.md`.
Cells: cell F1 / share of charts fully correct.

| Strategy | Synthetic (150) | Real GS (4) |
|---|---|---|
| plain VLM (image only) | 82.8% / 65% | 69.1% / 0% |
| grounded VLM (image + PDF text) | 79.0% / 61% | 61.7% / 0% |
| vector parser only | 98.8% / 96% | 71.9% / 75% |
| **hybrid (vector → VLM)** | **99.3% / 97%** | **82.9% / 75%** |

On the synthetic set the hybrid sends only 2 of 150 charts to the VLM; on the real set, 1 of 4
(the raster stock chart).

**Grounding made the 2B model worse.** It was worse on both sets, and on synthetic charts it turned
15 fully correct charts wrong while fixing 9. The failures show why: the model still has the right
numbers but puts them in the **wrong cells**. On the real Financing chart it filled the FICC series
with the printed stack totals (7.20, 7.89, 9.28, 11.45); on a pie it swapped two slices; on line charts
it shuffled and duplicated points. The text list adds totals and tick labels as extra numbers, and a
2B model can't tell which goes where. Reading digits was never the bottleneck (section 2.3);
assignment is. So the hybrid should fall back to the **plain** prompt with this model. Grounding
may still help a larger model; that is untested.

Note: the Ollama Q4 model's real-chart scores differ from the fp16 Colab run in section 2
(e.g. 0/4 vs 2/4 fully correct), so the two tables should not be compared directly.

---

## 5. What is not solved yet

| Gap | Why | Planned fix |
|---|---|---|
| **Raster charts** (stock performance p261, daily VaR p139) | They are embedded images, so there is no text layer and no drawings | VLM or OCR reads the tick labels and legend, then series are traced by colour mask with pixel → value calibration (report §3.2 step 5) |
| Dual-axis estimates (81% fully correct) | Small errors when picking which axis a line belongs to | Use the legend "(LHS)/(RHS)" hints and the line colour vs tick colour |
| Hybrid falls back to the grounded prompt | Grounding hurts the 2B model (section 4.3) | Fall back to the plain prompt; retest grounding with a larger model |
| LoRA trained on broken waterfalls | Generator bug, section 3.5 | Regenerate the training set and retrain if the fine-tuned path is kept |
| Overlapping category labels | One text object covers two bars, so the parser refuses | Split merged labels by matching them against the bar positions |
| **Only 4 real test charts** | This report has only ~5 data charts; the other large images are photos | Add charts from other filings (with permission to download) → target 50–80 real charts |
| Real charts drawn in unusual ways | Other publishers may draw bars as paths, or labels letter by letter | Test on the larger real set; the parser returns `None` instead of guessing, so the VLM covers these |

---

## 6. Lessons

1. **Look at each failure, not just the average.** "Real F1 went down" was really "one structural
   ambiguity plus one estimation miss, on a set of four".
2. **Don't ask a model for information the document already stores exactly.** For vector charts, the
   PDF *is* the data.
3. **Synthetic-only fine-tuning can hurt on real data** when the synthetic distribution misses real
   patterns. Check it against real data before trusting it.
4. **Make synthetic data go through the same path as real data** (PDF → PyMuPDF), so methods that
   depend on the PDF structure can be tested with exact labels.
5. **Prefer "I can't parse this" over a wrong answer.** The parser returns `None` and hands off,
   following FinixDoc's "better omission than error".

---

## 7. Files

| File | Role |
|---|---|
| `docintel/chart_vector.py` | Deterministic vector-chart parser |
| `docintel/chart_pipeline.py` | Vector → grounded VLM → plain VLM |
| `docintel/eval_charts.py` | Compares strategies on any eval set with `pdf/page/bbox` |
| `docintel/chartgen.py` | Synthetic charts; `--format pdf` adds a real text layer |
| `data/synth_charts_pdf/` | 150 synthetic PDF charts with gold tables |
| `data/charts_real/` | Real GS charts with gold tables and PDF provenance |
| `tests/test_chart_vector.py` | Number parsing, exact match on the 3 real vector charts, ≥85% on synthetic |
| `results/derender/20261211_qwen3-vl-2b-n4000.md` | The fine-tuning run (section 2) |
| `checkpoints/qwen3-vl-2b-instruct-n4000/` | The LoRA adapter from that run |
