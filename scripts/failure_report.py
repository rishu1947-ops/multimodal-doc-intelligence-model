"""Sort an end-to-end run's misses into buckets, and compare two runs question by question.

    python scripts/failure_report.py results/vanilla/<run>
    python scripts/failure_report.py results/vanilla/<before> results/vanilla/<after>

A miss goes into the first bucket that fits:
  unanswerable  the question has no answer in the document, but the system gave one
  error         the run raised an exception for this question
  retrieval     the numbers the answer needs were not in the evidence shown (values@k; older runs: region@k)
  calc          the model wrote a CALC line (the formula or its inputs were wrong; a bare-number CALC
                such as 'CALC: 1113' also counts: the model computed when it should have looked up)
  withheld      the model gave an answer, but an answer rule withheld it as CANNOT_DETERMINE
  abstained     the model itself answered CANNOT_DETERMINE although the evidence was there
  wrong_read    the evidence was there and the model gave a wrong value without a CALC

'repaired' marks a reply that had no ANSWER line and went through the format-repair call.
Reads only predictions.jsonl, so it works on every run in results/vanilla/.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

BUCKETS = ["retrieval", "calc", "wrong_read", "withheld", "abstained", "unanswerable", "error"]


def load(run: Path) -> list[dict]:
    path = run if run.suffix == ".jsonl" else run / "predictions.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evidence_key(records: list[dict]) -> str:
    """The retrieval measure this run has: values@k from 15 Dec on, else region@k, else hit@k."""
    for key in ("values@k", "region@k", "hit@k"):
        if any(key in r for r in records):
            return key
    return ""


def bucket(r: dict, ev_key: str) -> str | None:
    """The bucket of one record, or None if it was answered correctly."""
    if r.get("answer"):
        return None
    final = str(r.get("final") or "")
    if r.get("source") == "unanswerable":
        return "unanswerable"
    if r.get("error"):
        return "error"
    if ev_key and not r.get(ev_key):
        return "retrieval"
    if r.get("calc"):
        return "calc"
    if final.upper().startswith("CANNOT"):
        return "abstained" if r.get("check") in (None, "abstained") else "withheld"
    return "wrong_read"


def is_answer_run(records: list[dict]) -> bool:
    """Retrieval-only runs have no model reply to judge."""
    return any(r.get("raw") or r.get("final") for r in records)


def _short(x, n: int) -> str:
    s = str(x if x is not None else "")
    s = s.replace("|", "/").replace("\n", " ")       # keep markdown table cells intact
    return s if len(s) <= n else s[: n - 3] + "..."


def report(records: list[dict], name: str) -> str:
    ev = evidence_key(records)
    rows = [(r, bucket(r, ev)) for r in records]
    misses = [(r, b) for r, b in rows if b]
    n, right = len(records), len(records) - len(misses)
    counts = Counter(b for _, b in misses)
    out = [f"## {name}", "",
           f"Correct {right}/{n} ({right / n:.0%}). Misses {len(misses)}. Retrieval measured by `{ev or 'none'}`.",
           "", "| bucket | count | chart | table | cross | text | repaired |", "|---|---|---|---|---|---|---|"]
    for b in BUCKETS:
        if not counts[b]:
            continue
        mods = Counter(r.get("modality") for r, bb in misses if bb == b)
        rep = sum(1 for r, bb in misses if bb == b and r.get("repaired"))
        out.append(f"| {b} | {counts[b]} | {mods['chart']} | {mods['table']} | {mods['cross']} | "
                   f"{mods['text']} | {rep} |")
    out += ["", "| bucket | id | gold | given | CALC | check |", "|---|---|---|---|---|---|"]
    for b in BUCKETS:
        for r, bb in misses:
            if bb == b:
                out.append(f"| {b} | {r['id']} | {_short(r.get('gold'), 16)} | {_short(r.get('final'), 18)} | "
                           f"`{_short(r.get('calc'), 40)}` | {_short(r.get('check'), 32)} |")
    return "\n".join(out)


def compare(before: list[dict], after: list[dict]) -> str:
    """Right→wrong and wrong→right flips, matched by question id."""
    b_by, a_by = {r["id"]: r for r in before}, {r["id"]: r for r in after}
    ev = evidence_key(after)
    common = [i for i in a_by if i in b_by]
    fixed = [i for i in common if a_by[i].get("answer") and not b_by[i].get("answer")]
    broke = [i for i in common if b_by[i].get("answer") and not a_by[i].get("answer")]
    out = ["## Changes", "",
           f"{len(common)} questions in both runs: {len(fixed)} fixed, {len(broke)} broken, "
           f"net {len(fixed) - len(broke):+d}."]
    if fixed or broke:
        out += ["", "| change | id | before | after | bucket after |", "|---|---|---|---|---|"]
        for i in fixed:
            out.append(f"| fixed | {i} | {_short(b_by[i].get('final'), 18)} | {_short(a_by[i].get('final'), 18)} | |")
        for i in broke:
            out.append(f"| broken | {i} | {_short(b_by[i].get('final'), 18)} | {_short(a_by[i].get('final'), 18)} | "
                       f"{bucket(a_by[i], ev)} |")
    only = len(a_by) - len(common), len(b_by) - len(common)
    if any(only):
        out += ["", f"Not compared: {only[0]} only in the second run, {only[1]} only in the first."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path, help="one run directory, or two to compare (before, after)")
    args = p.parse_args(argv)
    if len(args.runs) > 2:
        p.error("give one run, or two to compare")
    runs = [(run, load(run)) for run in args.runs]
    for run, recs in runs:
        if not is_answer_run(recs):
            print(f"{run}: retrieval-only run, no answers to sort", file=sys.stderr)
            return 1
    print("\n\n".join(report(recs, run.name) for run, recs in runs))
    if len(runs) == 2:
        print("\n" + compare(runs[0][1], runs[1][1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
