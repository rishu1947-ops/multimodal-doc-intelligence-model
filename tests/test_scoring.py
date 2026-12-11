from docintel.scoring import extract_final_answer, parse_numbers, score


def g(answer, unit="usd_bn", tol=None, answer_type="numeric", aliases=None):
    return {"answer": answer, "unit": unit, "answer_type": answer_type,
            "tolerance": tol or {"type": "exact"}, "aliases": aliases or []}


def test_final_answer_marker():
    assert extract_final_answer("blah 3\nANSWER: $36.55 billion") == "$36.55 billion"


def test_exact_at_printed_precision():
    assert score("ANSWER: 36.55", g(36.55)).correct
    assert score("ANSWER: $36.55bn", g(36.55)).correct
    assert not score("ANSWER: 36.6", g(36.55)).correct


def test_unit_normalisation():
    assert score("ANSWER: $36,550 million", g(36.55)).correct
    assert score("ANSWER: 1 billion", g(1000, unit="usd_mn")).correct
    assert score("ANSWER: $1,000 million", g(1.0)).correct


def test_negative_parentheses():
    assert score("ANSWER: (68)", g(-68, unit="usd_mn")).correct
    assert score("ANSWER: -21", g(-21, unit="usd_mn")).correct


def test_relative_tolerance():
    est = {"type": "rel", "value": 0.05}
    assert score("ANSWER: 360", g(375.30, unit="index", tol=est)).correct
    assert not score("ANSWER: 340", g(375.30, unit="index", tol=est)).correct


def test_pct():
    assert score("ANSWER: 59.45%", g(59.45, unit="pct", tol={"type": "rel", "value": 0.01})).correct


def test_text_and_abstain():
    assert score("ANSWER: 2023", g("2023", answer_type="text")).correct
    assert not score("ANSWER: 2024", g("2023", answer_type="text")).correct
    un = g("CANNOT_DETERMINE", answer_type="unanswerable")
    assert score("ANSWER: CANNOT_DETERMINE", un).correct
    assert not score("ANSWER: 61.2", un).correct
    assert score("ANSWER: CANNOT_DETERMINE", g(5.0)).abstained


def test_last_number_is_conclusion():
    assert parse_numbers("from 9.40 to 14.89")[-1].value == 14.89
