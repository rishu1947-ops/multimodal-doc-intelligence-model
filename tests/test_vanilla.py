"""Vanilla end-to-end pipeline: tokenizer, BM25, page index on a generated PDF, citations, and
ask()/evaluate with a fake VLM (no Ollama needed)."""
import json
from types import SimpleNamespace

import fitz
import pytest

from docintel.backends import VLMResponse
from docintel.vanilla import evaluate, qa
from docintel.vanilla.index import BM25, PageIndex, relink_images, tokenize


def make_pdf(path, pages):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=10)
    doc.save(path)
    return path


@pytest.fixture
def report(tmp_path):
    return make_pdf(tmp_path / "report.pdf", [
        "Letter to shareholders. We had a strong year.",
        "Consolidated Statements of Earnings\nInvestment banking 9,348 7,738\nNet revenues 58,283",
        "Risk management. Value at risk declined.",
    ])


class FakeVLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def ask(self, prompt, images=None, system=None):
        self.calls.append({"prompt": prompt, "n_images": len(images or [])})
        return VLMResponse(self.reply, 0.5, "fake", None)


def test_tokenize_keeps_numbers_whole():
    assert tokenize("Net revenues were $58,283 (14.52%) in 2025") == [
        "net", "revenues", "were", "58,283", "14.52", "in", "2025"]


def test_bm25_ranks_matching_doc_first_and_skips_unrelated():
    bm = BM25([tokenize("apple banana"), tokenize("cherry apple apple"), tokenize("durian")])
    s = bm.scores("apple")
    assert s[1] > s[0] > 0 and s[2] == 0


def test_page_index_search_and_cache(report, tmp_path):
    ix = PageIndex.load(report, cache_dir=tmp_path / "cache")
    assert len(ix) == 3
    assert ix.search("investment banking revenues", k=3)[0][0] == 2
    assert ix.search("zzz unrelated", k=3) == []
    cached = list((tmp_path / "cache").glob("report-*.json"))
    assert len(cached) == 1
    assert PageIndex.load(report, cache_dir=tmp_path / "cache").pages == ix.pages


def test_parse_sources():
    assert qa.parse_sources("ANSWER: 5\nSOURCE: page 12") == [12]
    assert qa.parse_sources("SOURCE: pages 5 and 96, page 5") == [5, 96]
    assert qa.parse_sources("ANSWER: 5") == []


def test_ask_cites_shown_page_and_computes(report, tmp_path):
    ix = PageIndex.load(report, cache_dir=None)
    vlm = FakeVLM("Investment banking row.\nCALC: 9348 - 7738\nANSWER: CALC\nSOURCE: page 2")
    r = qa.ask(ix, "How much did investment banking revenues change?", vlm, k_text=2, k_images=1)
    assert r["text_pages"][0] == 2 and r["cited"] == [2] and r["citation_from"] == "model"
    assert r["calc_result"] == 1610 and float(r["answer"]) == 1610
    assert vlm.calls[0]["n_images"] == 1 and "[Page 2]" in vlm.calls[0]["prompt"]


def test_ask_falls_back_to_top_hit_when_citation_not_shown(report):
    ix = PageIndex.load(report, cache_dir=None)
    r = qa.ask(ix, "investment banking", FakeVLM("ANSWER: 9,348\nSOURCE: page 99"), k_text=1)
    assert r["cited"] == [2] and r["citation_from"] == "top_hit"


def test_ask_no_hits_abstains_without_calling_model(report):
    vlm = FakeVLM("ANSWER: 1")
    r = qa.ask(PageIndex.load(report, cache_dir=None), "zzz qqq", vlm)
    assert r["answer"] == "CANNOT_DETERMINE" and not vlm.calls


def test_evaluate_end_to_end_with_fake_model(report, tmp_path, monkeypatch):
    golden = tmp_path / "golden.jsonl"
    golden.write_text(json.dumps({
        "id": "q1", "doc": str(report), "question": "What were investment banking revenues?",
        "answer": 9348, "answer_type": "numeric", "aliases": [], "unit": "usd_mn",
        "tolerance": {"type": "exact"}, "modality": "table", "source": "table",
        "evidence": [{"page": 2, "bbox": [0, 0, 1, 1], "kind": "table"}]}) + "\n")
    monkeypatch.setattr(evaluate, "make_backend", lambda *a, **k: FakeVLM("ANSWER: 9,348\nSOURCE: page 2"))
    # no cache writes into the repo
    monkeypatch.setattr(evaluate, "PageIndex", SimpleNamespace(load=lambda pdf, **kw: PageIndex.load(pdf, cache_dir=None, **kw)))
    rdir = evaluate.run(golden, "fake", tmp_path / "out", k_text=2)
    rec = json.loads((rdir / "predictions.jsonl").read_text(encoding="utf-8"))
    assert rec["answer"] is True and rec["final"] == "9,348"
    assert rec["hit@1"] and rec["hit@k"] and rec["all@k"] and rec["cite"]
    summ = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
    assert summ["slices"]["ALL"]["answer"] == {"correct": 1, "n": 1}


def test_relink_images_points_at_images_folder():
    md = "Chart\n![](C:/tmp/x/images/report.pdf-0005-07.png)\n![alt](rel/a.png)"
    assert relink_images(md) == "Chart\n![](images/report.pdf-0005-07.png)\n![alt](images/a.png)"


def test_markdown_mode_pages_cache_and_report(report, tmp_path):
    ix = PageIndex.load(report, cache_dir=tmp_path / "cache", mode="markdown")
    assert ix.mode == "markdown" and len(ix) == 3
    assert "9,348" in ix.text(2)
    assert ix.search("investment banking revenues", k=1)[0][0] == 2
    out = next((tmp_path / "cache").glob("report-*-markdown"))
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "<!-- page 1 -->" in md and "<!-- page 3 -->" in md
    assert len(list((tmp_path / "cache").glob("report-*-markdown.json"))) == 1


def test_unknown_mode_rejected(report):
    with pytest.raises(ValueError):
        PageIndex.load(report, cache_dir=None, mode="html")
