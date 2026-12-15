import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("failure_report", ROOT / "scripts/failure_report.py")
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)


def rec(id_, answer=False, **kw):
    base = {"id": id_, "modality": "table", "source": "table", "answer": answer, "values@k": True,
            "final": "1", "raw": "ANSWER: 1", "calc": None, "check": "value found", "error": None}
    base.update(kw)
    return base


def test_correct_answer_has_no_bucket():
    assert fr.bucket(rec("a", answer=True), "values@k") is None


def test_bucket_order():
    ev = "values@k"
    # unanswerable wins over everything, retrieval over calc
    assert fr.bucket(rec("a", source="unanswerable", **{"values@k": False}), ev) == "unanswerable"
    assert fr.bucket(rec("a", error="boom"), ev) == "error"
    assert fr.bucket(rec("a", calc="1 / 2", **{"values@k": False}), ev) == "retrieval"
    assert fr.bucket(rec("a", calc="(15.0 - 7.5) / 7.5 * 100"), ev) == "calc"
    assert fr.bucket(rec("a", final="CANNOT_DETERMINE", check="abstained"), ev) == "abstained"
    assert fr.bucket(rec("a", final="CANNOT_DETERMINE", check="answer type: asks for a year"), ev) == "withheld"
    assert fr.bucket(rec("a", final="81.6"), ev) == "wrong_read"


def test_evidence_key_falls_back_for_old_runs():
    assert fr.evidence_key([{"values@k": True, "region@k": True}]) == "values@k"
    assert fr.evidence_key([{"region@k": True, "hit@k": True}]) == "region@k"
    assert fr.evidence_key([{"hit@k": True}]) == "hit@k"
    assert fr.evidence_key([{}]) == ""


def test_retrieval_only_run_detected():
    assert not fr.is_answer_run([{"id": "a", "raw": None, "final": None}])
    assert fr.is_answer_run([rec("a")])


def test_report_counts_and_cells():
    recs = [rec("ok", answer=True), rec("r", **{"values@k": False}), rec("c", calc="a | b")]
    text = fr.report(recs, "run")
    assert "Correct 1/3" in text
    assert "| retrieval | 1 |" in text and "| calc | 1 |" in text
    assert "a / b" in text            # a pipe inside a cell would break the table


def test_compare_flips():
    before = [rec("a", answer=True), rec("b"), rec("c", answer=True)]
    after = [rec("a"), rec("b", answer=True), rec("c", answer=True), rec("d")]
    text = fr.compare(before, after)
    assert "3 questions in both runs: 1 fixed, 1 broken, net +0" in text
    assert "1 only in the second run" in text


def test_main_on_files(tmp_path, capsys):
    for name, recs in {"before": [rec("a"), rec("b", answer=True)],
                       "after": [rec("a", answer=True), rec("b", answer=True)]}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    assert fr.main([str(tmp_path / "before"), str(tmp_path / "after")]) == 0
    assert "1 fixed, 0 broken, net +1" in capsys.readouterr().out
