# Morgan Stanley 2025: held-out test set (Phase 3)

201 questions about two Morgan Stanley filings. This set was written to measure the pipeline on a
document it was never tuned on. The Goldman Sachs set (`data/goldman_2025/`) is the dev set.

## The rule: this set is locked

- Run it only at the **end of a phase** (see `docs/next-steps-plan.md`), never while developing.
- Never change a prompt, a rule or retrieval because of what one of its questions did. Doing that
  turns it into a second dev set, and its score stops meaning anything.
- If a gold answer turns out to be wrong, fix it in `build_golden.py`, note it in the log, and
  rerun the whole set.

## The PDFs (not in git)

Put them in `data/morgan_stanley_2025/pdf/`:

| file | source |
|---|---|
| `ms-2025-shareholder-letter.pdf` (16 pp.) | https://www.morganstanley.com/content/dam/msdotcom/en/about-us-2026ams/2026_Shareholder_Letter.pdf |
| `ms-2025-10k.pdf` (160 pp.) | https://www.morganstanley.com/content/dam/msdotcom/en/about-us-ir/shareholder/10k2025/10k1225.pdf |

The letter is dated March 2026 and covers 2025 results. The 10-K is for the year ended
December 31, 2025.

## What is in it

| | letter | 10-K | all |
|---|---|---|---|
| items | 46 | 155 | 201 |

By modality: chart 58, table 112, text 22, cross 9.
By source: printed label 36, table 84, text 22, derived 51, unanswerable 8.

- The questions use natural wording only. They do not say "according to the chart on p. 4".
- Charts: the letter's EPS / ROTCE bars (p. 4), Wealth Management bars (p. 5) and the global-scale
  graphic (p. 9). In the 10-K: the bar charts on pp. 27–29 and the two histograms on p. 64.
- Every item names its own `doc`. The evaluator indexes each PDF separately, so no question needs
  both documents.
- New fields, compared with the Goldman set:
  - `inputs`: the printed numbers a derived answer is computed from. `check_golden.py` and
    values@k use them.
  - `alt_evidence`: other regions that print the same value (for example, 2023 net revenues
    appear on pp. 27, 28, 29 and 80). These count for hit@k and region@k.
  - `split: "test"`.
- New units: `usd_tn`, `usd_k`, `bps`, `ratio`. Each has a prompt hint in `docintel/baseline.py`.

## Build and check

```
python data/morgan_stanley_2025/build_golden.py   # writes golden_test.jsonl
python data/morgan_stanley_2025/check_golden.py   # every answer / input printed in its evidence
python -m docintel.vanilla eval --pipeline regions --golden data/morgan_stanley_2025/golden_test.jsonl
```

`check_golden.py` checks that every gold value (or every input of a derived item) is printed
inside its evidence box. It also checks that every box is a region the index can return. It does
not check that the value sits in the right row or column. That part is the sign-off.

## Sign-off

Every item starts with `verified=false`. To sign one off:

1. Open the page.
2. Read the question, and check that the answer is the only reasonable reading.
3. Check the arithmetic of derived items.
4. Add the item's id to `VERIFIED` in `build_golden.py` and rebuild.

Report the test score with the number of verified items, e.g. "test 74% (201 items, 120 verified)".
