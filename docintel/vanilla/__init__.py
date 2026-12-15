"""Vanilla end-to-end pipeline: any PDF + any question -> answer with page citations.

Nothing is given by hand: the system finds the evidence itself.

    index.py     ingest: one chunk per page (its native PDF text); retrieve: BM25 over pages
    qa.py        top pages' text + the top page's image -> VLM -> CALC / ANSWER / SOURCE
    evaluate.py  golden set: answer accuracy, page hit@k, citation accuracy
    __main__.py  CLI: index | ask | eval

This is the reference point. The tuned parts elsewhere in `docintel` (chart_vector, chart_raster,
structure_table, decompose, ...) get added back one at a time, each measured against this.
"""
