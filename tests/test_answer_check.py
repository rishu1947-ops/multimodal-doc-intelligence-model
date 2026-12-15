"""Answer rules: lookup vs calculation, the evidence gate, first-valid CALC, lookup CALC ignored."""
from docintel.answer_check import check, gate, needs_calculation
from docintel.qa_tools import apply_calculator


def test_needs_calculation():
    assert needs_calculation("By what percentage did net revenues grow from 2024 to 2025?")
    assert needs_calculation("What was the efficiency ratio (total operating expenses / net revenues)?")
    assert needs_calculation("How much did market making revenues change from 2024 to 2025?")
    assert not needs_calculation("What were investment banking revenues in 2025?")
    assert not needs_calculation("Which year had the highest Equities financing net revenues?")
    assert not needs_calculation("What was the average number of diluted common shares in 2024?")


def test_first_valid_calc_wins_over_a_junk_loop():
    reply = "CALC: (41453 - 35067) / 35067 * 100\n" + "CALC: 181.567\n" * 10 + "CALC: 181"
    _, info = apply_calculator(reply)
    assert round(info["calc_result"], 2) == 18.21


def test_first_calc_that_fails_falls_through_to_the_next():
    _, info = apply_calculator("CALC: total / 2\nCALC: 10 / 4\nANSWER: CALC")
    assert info["calc_result"] == 2.5


def test_lookup_ignores_calc_unless_answer_defers():
    text, info = apply_calculator("CALC: 105804 / 105804\nANSWER: 12.7", lookup=True)
    assert info["calc_result"] is None and text.strip().endswith("ANSWER: 12.7")
    _, info = apply_calculator("CALC: 2 + 3\nANSWER: CALC", lookup=True)
    assert info["calc_result"] == 5


def test_evidence_gate():
    ctx = "Provision for credit losses | 2025: -1,113 | 2024: 1,348\nNet revenues $58.28 billion"
    assert check("-1,113", None, ctx, lookup=True)[0]
    assert not check("1113", None, ctx, lookup=True)[0]           # lost sign is caught
    assert check("58,280", None, ctx, lookup=True)[0]             # $bn <-> $mn rescale allowed
    assert not check("999", None, ctx, lookup=True)[0]
    assert check("CANNOT_DETERMINE", None, ctx, lookup=True)[0]
    assert check("2019", None, "2019 2025 bars", lookup=True)[0]
    assert check("12.3", "1348 / -1113 * 100", ctx, lookup=False)[0]
    assert not check("12.3", "1348 / 777 * 100", ctx, lookup=False)[0]   # made-up input
    assert gate("ANSWER: 5", False).endswith("ANSWER: CANNOT_DETERMINE")
    assert gate("ANSWER: 5", True) == "ANSWER: 5"


def test_has_answer_line():
    from docintel.answer_check import has_answer_line
    assert has_answer_line("Row X.\nANSWER: 5")
    assert not has_answer_line("EVIDENCE 2: Net earnings 2023: $7,907\n" * 5)
    assert not has_answer_line("ANSWER:")


def test_calc_operands_are_unsigned():
    ctx = "Net interest income | 2025: 13,559 | 2024: 8,056\nMarket making 2023: 18,238"
    assert check("68.3", "(13,559 - 8,056) / 8,056 * 100", ctx, lookup=False)[0]
    assert check("-245", "17993 - 18238", "17,993 18,238", lookup=False)[0]
    assert check("1.5", "-1,113 / 742", "(1,113) and 742", lookup=False)[0]


def test_cut_repetition_stops_at_first_repeated_sentence():
    from docintel.answer_check import cut_repetition
    loop = "ROE for 2025 was 15.0%. The ROE for 2025 was 15.0%. " + "The ROE for 2025 was 15.0%. " * 40
    assert cut_repetition(loop) == "ROE for 2025 was 15.0%. The ROE for 2025 was 15.0%."
    assert len(cut_repetition("word " * 1000)) <= 800


def test_repair_prompt_shows_only_question_and_cut_draft():
    from docintel.answer_check import repair_prompt
    p = repair_prompt("What was ROE in 2025?", "It was 15.0%. It was 15.0%. It was 15.0%.")
    assert "What was ROE in 2025?" in p and p.count("It was 15.0%") == 1 and "ANSWER:" in p


def test_ask_regions_repairs_a_reply_without_answer_line(monkeypatch):
    from types import SimpleNamespace
    from docintel import qa_tools
    from docintel.backends import VLMResponse
    from docintel.vanilla import qa

    region = SimpleNamespace(page=91)
    monkeypatch.setattr(qa, "retrieve_evidence",
                        lambda ix, q, k: ([(region, 1.0)], [{"page": 91, "bbox": [0, 0, 9, 9], "kind": "table"}]))
    monkeypatch.setattr(qa_tools, "build_context", lambda item, pdf, vlm: ("ROE | 2025: 15.0%", ["table:rows"]))

    class LoopingVLM:
        def __init__(self):
            self.prompts = []

        def ask(self, prompt, images=None, system=None):
            self.prompts.append(prompt)
            text = ("The ROE for 2025 was 15.0%. " * 30 if len(self.prompts) == 1
                    else "15.0%\nSOURCE: page 91")          # repair replies often drop 'ANSWER:'
            return VLMResponse(text, 1.0, "fake", {})

    rindex = SimpleNamespace(pdf="x.pdf")
    vlm = LoopingVLM()
    r = qa.ask_regions(rindex, "What was the firm's ROE in 2025?", vlm, k_images=0, decomp=False)
    assert r["repaired"] and r["answer"] == "15.0%" and r["supported"] and len(vlm.prompts) == 2
    assert r["draft"].startswith("The ROE for 2025")

    vlm = LoopingVLM()        # repair off: the loop is withheld as before
    r = qa.ask_regions(rindex, "What was the firm's ROE in 2025?", vlm, k_images=0, decomp=False, repair=False)
    assert not r["repaired"] and r["answer"] == "CANNOT_DETERMINE" and len(vlm.prompts) == 1


def test_restates_rejects_numbers_the_draft_never_gave():
    from docintel.answer_check import restates
    draft = "The impact from the Apple Card transition was $2.26 billion. Total revenues were $58.28 billion."
    assert restates(draft, "$2.26 billion") and restates(draft, "CANNOT_DETERMINE") and restates(draft, "Goldman Sachs")
    assert not restates(draft, "56.02")             # 58.28 - 2.26: a calculation the draft never made
    assert not restates("ROE for 2025 was 15.0%.", "ROE for 2025 was 15.0% for 2025. The ROE was 15.0%.")


def test_answer_type():
    from docintel.answer_check import answer_type_ok
    assert answer_type_ok("In which year did X first exceed $5 billion?", "2023")[0]
    assert not answer_type_ok("Between 2021 and 2025, which year had the highest X?", "3350")[0]
    assert answer_type_ok("Between 2021 and 2025, which year had the highest X?", "2025")[0]
    assert answer_type_ok("In the 'AWM' chart, which year had the highest X?", "2025")[0]
    assert not answer_type_ok("Of A, B and C, which had the highest return?", "375.30")[0]
    assert answer_type_ok("Of A, B and C, which had the highest return?", "Goldman Sachs")[0]
    assert answer_type_ok("What was ROE in 2025?", "15.0%")[0]
    assert answer_type_ok("Which year ...?", "CANNOT_DETERMINE")[0]


def test_parse_repair_reads_a_bare_value_as_the_answer():
    from docintel.answer_check import parse_repair
    assert parse_repair("15.0%") == "ANSWER: 15.0%"
    assert parse_repair("$13.43 billion  \nSOURCE: page 101") == "ANSWER: $13.43 billion\nSOURCE: page 101"
    assert parse_repair("ANSWER: 2.26\nSOURCE: page 5") == "ANSWER: 2.26\nSOURCE: page 5"
    assert parse_repair("SOURCE: page 3") == "" and parse_repair("  ") == ""


def test_formula_hint():
    from docintel.answer_check import formula_hint
    cases = {
        "By how many percentage points did the firm's ROE change from 2023 to 2025?": "points_change",
        "What was the compound annual growth rate of a $100 investment from 2020 to 2025?": "cagr",
        "What was the AWM pre-tax margin (pre-tax earnings divided by net revenues) in 2025?": "margin",
        "By what percentage did net interest income grow from 2024 to 2025?": "pct_change",
        "What was the year-over-year growth in AWM's total durable revenues from 2024 to 2025?": "pct_change",
        "What percentage of combined FICC and Equities net revenues in 2025 came from financing?": "share",
        "What was the effective tax rate (provision for taxes divided by pre-tax earnings) in 2025, "
        "as a percentage?": "share",
        "What were Equities net revenues in 2025 excluding financing?": "difference",
        "What were investment banking and investment management revenues combined in 2025?": "total",
        "By how much did market making revenues change from 2023 to 2025, in $ millions?": "change(",
    }
    for q, fn in cases.items():
        assert f"CALC: {fn}" in formula_hint(q), q
    assert formula_hint("What were investment banking revenues in 2025?") == ""   # lookup: no hint


def test_evidence_check_reads_formula_arguments():
    ctx = "ROE 2025: 15.0% 2023: 7.5%"
    assert check("7.5", "points_change(new=15.0%, old=7.5%)", ctx, lookup=False) == (True, "CALC inputs found")
    ok, why = check("10", "points_change(new=17.5, old=7.5)", ctx, lookup=False)
    assert not ok and "17.5" in why


def test_formula_hint_only_on_calculation_questions(monkeypatch):
    """A lookup question's prompt is the plain one; a calculation question's names one formula, and a
    reply with a valid CALC but no ANSWER line is computed, not sent to format repair."""
    from types import SimpleNamespace
    from docintel import qa_tools
    from docintel.backends import VLMResponse
    from docintel.vanilla import qa

    region = SimpleNamespace(page=160)
    monkeypatch.setattr(qa, "retrieve_evidence",
                        lambda ix, q, k: ([(region, 1.0)], [{"page": 160, "bbox": [0, 0, 9, 9], "kind": "table"}]))
    monkeypatch.setattr(qa_tools, "build_context",
                        lambda item, pdf, vlm: ("Market making | 2025: 17,993 | 2023: 18,238", ["table:rows"]))

    class FakeVLM:
        def __init__(self, reply):
            self.reply, self.prompts = reply, []

        def ask(self, prompt, images=None, system=None):
            self.prompts.append(prompt)
            return VLMResponse(self.reply, 1.0, "fake", {})

    rindex = SimpleNamespace(pdf="x.pdf")
    vlm = FakeVLM("CALC: change(new=17993, old=18238)\nSOURCE: page 160")
    r = qa.ask_regions(rindex, "By how much did market making revenues change from 2023 to 2025?", vlm,
                       k_images=0, decomp=False, formulas=True)
    assert "calculator function change" in vlm.prompts[0]
    assert len(vlm.prompts) == 1 and not r["repaired"] and r["calc_result"] == -245 and r["supported"]

    vlm = FakeVLM("ANSWER: 17,993\nSOURCE: page 160")
    qa.ask_regions(rindex, "What were market making revenues in 2025?", vlm, k_images=0, decomp=False,
                   formulas=True)
    assert "calculator function" not in vlm.prompts[0]


def test_bare_number_calc_is_used_when_the_answer_defers_to_it():
    text, info = apply_calculator("Platform Solutions row\nCALC: -1380\nANSWER: CALC", lookup=True)
    assert info["calc_result"] == -1380 and text.endswith("ANSWER: -1380.0")
    # an arithmetic CALC still wins over a bare number, wherever it is
    _, info = apply_calculator("CALC: 181.567\nCALC: (41453 - 35067) / 35067 * 100\nANSWER: CALC")
    assert round(info["calc_result"], 2) == 18.21
    # the model's own answer is kept when it doesn't defer to the CALC
    text, info = apply_calculator("CALC: 3.35\nANSWER: 2025")
    assert info["calc_result"] is None and text.endswith("ANSWER: 2025")


def test_markdown_labels_are_read():
    text, info = apply_calculator("**CALC:** min(81.6, 84.8, 76.6, 68.8)\n**ANSWER:** CALC\n**SOURCE**: page 139")
    assert info["calc_result"] == 68.8 and text.endswith("ANSWER: 68.8")
    _, info = apply_calculator("**CALC:** ((375.30 / 100) ** (1 / 5) - 1) * 100\n**ANSWER**: CALC")
    assert round(info["calc_result"], 2) == 30.28           # '**' inside the expression is a power
