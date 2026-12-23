"""驗證全假模組流程、載入切換與查核代理資訊隔離。"""

import pytest

from common import llm
from common.contracts import (
    CaseItem, CheckOutput, CheckView, Claim, Confidence, Conflict, DiffType, DocStatus, ErrorType,
    ExecOutput, FinalReport, ItemType, LogEntry, PrecedenceResult, Review, RuleCheckResult, Verdict,
)
from module_f_graph.graph import InteractiveReview, review_case
from module_f_graph.loader import load_modules
from stubs import fakes
from module_e_check import checker as real_checker, llm_steps
from module_c_io.render import report_render


ALL_FAKES = {"A", "B", "C", "D", "E"}


def test_loader_switches_individual_modules():
    modules = load_modules({"A", "B", "C", "D"})
    assert all(modules[code] is fakes for code in "ABCD")
    assert modules["E"].__name__ == "module_e_check.checker"


@pytest.mark.parametrize(("case_id", "overall"), [
    ("S2", Verdict.DISPUTED), ("N02", Verdict.FAIL), ("D01", Verdict.DISPUTED),
])
def test_fake_pipeline(case_id, overall):
    case = fakes.load_case(case_id)
    report, log = review_case(case.raw_text, case_id, use_fakes=ALL_FAKES)

    assert isinstance(report, FinalReport)
    assert FinalReport.model_validate_json(report.model_dump_json()) == report
    assert report.case_id == case_id
    assert report.preliminary is True
    assert report.overall == overall
    assert [item.item_id for item in report.items] == [item.item_id for item in case.items]
    assert isinstance(log, list)
    assert all(isinstance(entry, LogEntry) for entry in log)
    assert [entry.node for entry in log[:8]] == [
        "preprocess", "scope", "resolve", "conflict", "rules", "executor",
        "checker", "adjudicate",
    ]
    assert log[-1].node == "finalize"
    assert sum(entry.node == "checker" for entry in log) <= 2
    assert all(entry.sec >= 0 and entry.llm_calls == 0 for entry in log)


def test_checker_only_receives_claim_summaries(monkeypatch):
    original_executor = fakes.run_executor
    original_checker = fakes.run_checker
    observed = []
    private_reason = "測試用執行代理私有理由"
    private_fact = "測試用執行代理私有事實"
    private_chunk = "測試用執行代理私有片段識別碼"
    snippets = []

    def executor(view, tools):
        assert set(tools) == {"regs_search", "rule_check"}
        hits = tools["regs_search"]("校外實習時數")
        assert hits and all(hit.doc_id in view.applicable_doc_ids for hit in hits)
        snippets.extend(hit.text for hit in hits)
        result = original_executor(view, tools)
        result.claims[0].reasoning = private_reason
        result.claims[0].key_facts = [private_fact]
        result.snippet_ids.append(private_chunk)
        return result

    def checker(view, tools):
        assert isinstance(view, CheckView)
        assert set(tools) == {"regs_search_full", "rule_check", "citation_verify"}
        assert view.exec_claims
        assert all(set(claim.model_dump()) == {"item_id", "verdict", "cites"} for claim in view.exec_claims)
        serialized = view.model_dump_json()
        for private in (private_reason, private_fact, private_chunk, *snippets):
            assert private not in serialized
        observed.append(view)
        return original_checker(view, tools)

    monkeypatch.setattr(fakes, "run_executor", executor)
    monkeypatch.setattr(fakes, "run_checker", checker)
    case = fakes.load_case("N02")
    review_case(case.raw_text, case.case_id, use_fakes=ALL_FAKES)
    assert len(observed) == 1


@pytest.fixture
def review_scenario(monkeypatch):
    item_id = "R_HOURS_PER_CREDIT"
    school = "SCH-IMPL-20250501:第4點"
    same_level = "SCH-IMPL-20250501:第5點"
    ministry = "MOE-LAW-COOP-20250623:第6-2條"
    case = fakes.load_case("N02")
    verify = fakes.citation_verify
    private = ("EXEC_PRIVATE_REASON", "EXEC_PRIVATE_FACT", "EXEC_PRIVATE_CHUNK", "EXEC_PRIVATE_SNIPPET")

    def run(
        *, item_type=ItemType.RULE_TEXT, outcomes=(Verdict.PASS,), check_cite=school,
        citation_status=DocStatus.CURRENT, missing_docs=None, added_cites=None,
        conflicts=(), exec_cites=None, statuses=None, completeness=(True, True),
        error_types=(ErrorType.NONE, ErrorType.NONE), rule_cite=school, search_status=(True, True),
    ):
        item = case.items[0].model_copy(update={"type": item_type})
        test_case = case.model_copy(update={"items": [item]})
        seen_rounds, executor_calls = [], []
        original_rule = fakes.rule_check

        def rule_check(case, item_id):
            if item_type == ItemType.THRESHOLD:
                return original_rule(case, item_id).model_copy(update={"cites": [rule_cite]})
            return RuleCheckResult(
                item_id=item_id, applicable=True, cites=[rule_cite], missing_docs=missing_docs or [],
            )

        def executor(view, tools):
            executor_calls.append(view)
            view.case.internship.facts.append(private[3])
            return ExecOutput(
                claims=[Claim(item_id=item_id, verdict=Verdict.PASS, cites=exec_cites or [school],
                              reasoning=private[0], key_facts=[private[1], private[3]])],
                snippet_ids=[private[2]],
            )

        def checker(view, tools):
            seen_rounds.append(view)
            assert set(tools) == {"regs_search_full", "rule_check", "citation_verify"}
            assert isinstance(view, CheckView)
            assert all(marker not in view.model_dump_json() for marker in private)
            assert set(view.exec_claims[0].model_dump()) == {"item_id", "verdict", "cites"}
            verdict = outcomes[view.round - 1]
            return CheckOutput(
                reviews=[Review(
                    item_id=item_id, verdict=verdict, agrees=verdict == Verdict.PASS,
                    cites=[check_cite], added_cites=added_cites or [], error_type=error_types[view.round - 1],
                )],
                completeness_ok=completeness[view.round - 1],
                search_ok=search_status[view.round - 1],
            )

        def citation_verify(cite):
            return verify(cite).model_copy(update={"status": (statuses or {}).get(cite, citation_status)})

        monkeypatch.setattr(fakes, "case_extract", lambda *_: test_case)
        monkeypatch.setattr(fakes, "rule_check", rule_check)
        monkeypatch.setattr(fakes, "rule_conflict", lambda *_: [
            Conflict(conflict_id="C1", topic="測試規章衝突", item_ids=[item_id],
                     cites=list(conflicts), summary="測試用衝突")
        ] if conflicts else [])
        monkeypatch.setattr(fakes, "run_executor", executor)
        monkeypatch.setattr(fakes, "run_checker", checker)
        monkeypatch.setattr(fakes, "citation_verify", citation_verify)
        report, log = review_case(case.raw_text, case.case_id, use_fakes=ALL_FAKES)
        assert len(executor_calls) == 1
        return report, log, seen_rounds

    return run, item_id, same_level, ministry


@pytest.mark.parametrize(("search_ok", "confidence", "note"), [
    (True, Confidence.MEDIUM, None),
    (False, Confidence.MEDIUM, "查核代理檢索工具故障"),
    (None, Confidence.MEDIUM, "查核代理未執行檢索或狀態未知"),
])
def test_rule_text_confidence_stays_medium_without_confirmed_support(review_scenario, search_ok, confidence, note):
    run, _, _, _ = review_scenario
    report, log, views = run(search_status=(search_ok,))
    assert report.overall == Verdict.PASS
    assert report.items[0].confidence == confidence
    assert report.human_review_items == []
    assert [view.round for view in views] == [1]
    assert [entry.note for entry in log if entry.node == "adjudicate"] == [note or ""]
    warning = "查核代理未完成獨立檢索，請人工核對引文"
    assert report.items[0].reason == (
        "EXEC_PRIVATE_REASON" if search_ok is True else f"EXEC_PRIVATE_REASON；{warning}"
    )
    assert (warning in report_render(report, views[0].case)) is (search_ok is not True)


@pytest.mark.parametrize(("article", "verdict", "confidence"), [
    ("第5點", Verdict.DISPUTED, Confidence.LOW),
    ("第99點", Verdict.DISPUTED, Confidence.LOW),
])
@pytest.mark.parametrize("has_hits", [False, True])
def test_real_checker_without_model_goes_to_human(
    monkeypatch, article, verdict, confidence, has_hits,
):
    """查核模型沒有回答時，查核代理只是沿用執行代理的判定，不能當成查過。"""
    item = CaseItem(item_id="R_ORG_QUALIFICATION", type=ItemType.RULE_TEXT, question="實習合作機構資格")
    case = fakes.load_case("N02").model_copy(update={"items": [item]})
    cite = f"SCH-IMPL-20250501:{article}"
    original_checker = real_checker.run_checker
    checked = []

    def offline_llm(*args, **kwargs):
        raise RuntimeError("測試程式查核路徑")

    def checker(view, tools):
        output = original_checker(view, tools)
        assert output.search_ok is True and bool(output.snippet_ids) == has_hits
        checked.append(view.round)
        return output

    hits = fakes.regs_search_full("實習合作機構資格")[:1] if has_hits else []
    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "regs_search_full", lambda query, k=5: hits)
    monkeypatch.setattr(fakes, "run_executor", lambda *_: ExecOutput(
        claims=[Claim(item_id=item.item_id, verdict=Verdict.PASS, cites=[cite])],
    ))
    monkeypatch.setattr(llm_steps, "llm", offline_llm)
    monkeypatch.setattr(real_checker, "run_checker", checker)

    report, _ = review_case(case.raw_text, case.case_id, use_fakes=ALL_FAKES - {"E"})
    assert report.items[0].verdict == verdict
    assert report.items[0].confidence == confidence
    assert report.human_review_items == [item.item_id]
    if article == "第5點":
        assert "查核代理未完成查核" in report.items[0].reason
    assert checked == ([1] if article == "第5點" else [1, 2])


@pytest.mark.parametrize("exec_verdict", [Verdict.PASS, Verdict.INSUFFICIENT, Verdict.FAIL])
@pytest.mark.parametrize("item_type", [ItemType.RULE_TEXT, ItemType.DOCUMENT])
def test_unjudged_review_is_never_adopted(monkeypatch, item_type, exec_verdict):
    """不論執行代理判什麼，查核沒完成就轉人工，不進第二輪，紀錄寫得出原因。"""
    item = CaseItem(item_id="R_ORG_QUALIFICATION", type=item_type, question="實習合作機構資格")
    case = fakes.load_case("N02").model_copy(update={"items": [item]})
    cite, rounds = "SCH-IMPL-20250501:第5點", []

    def checker(view, tools):
        rounds.append(view.round)
        return CheckOutput(completeness_ok=True, search_ok=True, reviews=[Review(
            item_id=item.item_id, agrees=True, verdict=exec_verdict, cites=[cite], judged=False)])

    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "run_executor", lambda *_: ExecOutput(
        claims=[Claim(item_id=item.item_id, verdict=exec_verdict, cites=[cite])]))
    monkeypatch.setattr(fakes, "rule_check", lambda *_: RuleCheckResult(
        item_id=item.item_id, applicable=True, cites=[cite]))
    monkeypatch.setattr(fakes, "run_checker", checker)
    report, log = review_case(case.raw_text, case.case_id, use_fakes=ALL_FAKES)
    final = report.items[0]
    assert (final.verdict, final.confidence) == (Verdict.DISPUTED, Confidence.LOW)
    assert "查核代理未完成查核" in final.reason and rounds == [1]
    assert any("查核代理未完成查核" in entry.note for entry in log if entry.node == "adjudicate")


def test_threshold_can_keep_high_with_independent_rule_calculation(monkeypatch):
    case = fakes.load_case("N02")
    cite = "SCH-IMPL-20250501:第4點"

    def offline_llm(*args, **kwargs):
        raise RuntimeError("測試程式查核路徑")

    monkeypatch.setattr(llm_steps, "llm", offline_llm)
    report, _ = review_case(case.raw_text, case.case_id, use_fakes=ALL_FAKES - {"E"})
    items = {item.item_id: item for item in report.items}
    assert report.overall == Verdict.FAIL
    assert items["R_HOURS_PER_CREDIT"].verdict == Verdict.FAIL
    assert items["R_HOURS_PER_TERM"].verdict == Verdict.PASS
    assert all(item.confidence == Confidence.HIGH and item.cites == [cite] for item in items.values())
    assert not report.human_review_items


@pytest.mark.parametrize("second_verdict", [Verdict.PASS, Verdict.FAIL])
@pytest.mark.parametrize("second_search_ok", [True, False, None])
def test_second_round_uses_only_checker_and_dispute_cards(review_scenario, second_verdict, second_search_ok):
    run, item_id, _, _ = review_scenario
    report, log, views = run(outcomes=(Verdict.FAIL, second_verdict), search_status=(True, second_search_ok))
    notes = [entry.note for entry in log if entry.node == "adjudicate"]
    assert len(notes) == 2 and "檢索工具故障" not in notes[0]
    assert ("檢索工具故障" in notes[1]) is (second_search_ok is False)
    assert ("狀態未知" in notes[1]) is (second_search_ok is None)
    warning = "查核代理未完成獨立檢索，請人工核對引文"
    assert (warning in report.items[0].reason) is (second_search_ok is not True)
    assert [view.round for view in views] == [1, 2]
    assert views[0].dispute_cards == []
    assert views[1].exec_claims == views[0].exec_claims
    card, = views[1].dispute_cards
    assert (card.item_id, card.round, card.diff_type) == (item_id, 1, DiffType.ARTICLE)
    if second_verdict == Verdict.PASS:
        assert report.items[0].confidence == Confidence.MEDIUM
        assert report.overall == Verdict.PASS
        assert report.human_review_items == []
    else:
        assert report.items[0].confidence == Confidence.LOW
        assert report.items[0].dispute.round == 2
        assert report.overall == Verdict.DISPUTED
        assert report.human_review_items == [item_id]


def test_fact_disagreement_goes_directly_to_human_review(review_scenario):
    run, item_id, _, _ = review_scenario
    report, _, views = run(item_type=ItemType.FACT, outcomes=(Verdict.FAIL,))
    assert [view.round for view in views] == [1]
    assert report.human_review_items == [item_id]
    assert report.items[0].dispute.diff_type == DiffType.FACT
    assert report.items[0].confidence == Confidence.LOW


def test_threshold_overrides_wrong_agent_and_logs_error(review_scenario):
    run, item_id, _, _ = review_scenario
    report, log, views = run(item_type=ItemType.THRESHOLD, outcomes=(Verdict.FAIL,))
    assert [view.round for view in views] == [1]
    assert report.overall == Verdict.FAIL
    assert report.items[0].confidence == Confidence.MEDIUM
    assert report.items[0].dispute.diff_type == DiffType.VALUE
    assert any(item_id in entry.note and "代理錯誤" in entry.note for entry in log)


def test_missing_documents_are_aggregated(review_scenario):
    run, _, _, _ = review_scenario
    report, _, views = run(item_type=ItemType.DOCUMENT, missing_docs=["CONTRACT"])
    assert [view.round for view in views] == [1]
    assert report.overall == Verdict.INSUFFICIENT
    assert report.missing_docs == report.items[0].missing_docs == ["CONTRACT"]


@pytest.mark.parametrize("status", [DocStatus.UNVERIFIED, DocStatus.AMENDED, DocStatus.CURRENT])
def test_unusable_citation_cannot_converge(review_scenario, status):
    run, item_id, same_level, _ = review_scenario
    cite = "SCH-IMPL-20250501:第99點" if status == DocStatus.CURRENT else same_level
    report, _, _ = run(outcomes=(Verdict.PASS, Verdict.PASS), check_cite=cite, citation_status=status)
    assert report.overall == Verdict.DISPUTED
    assert report.items[0].confidence == Confidence.LOW
    assert report.human_review_items == [item_id]


def test_checker_added_citations_lower_confidence(review_scenario):
    run, _, same_level, _ = review_scenario
    report, _, views = run(added_cites=[same_level])
    assert [view.round for view in views] == [1]
    assert report.items[0].confidence == Confidence.MEDIUM
    assert same_level in report.items[0].cites


def test_different_levels_create_version_dispute(review_scenario):
    run, _, _, ministry = review_scenario
    _, _, views = run(outcomes=(Verdict.FAIL, Verdict.PASS), check_cite=ministry)
    assert views[1].dispute_cards[0].diff_type == DiffType.VERSION


def test_resolved_conflict_caps_confidence_at_medium(review_scenario):
    run, _, _, ministry = review_scenario
    school = "SCH-IMPL-20250501:第4點"
    report, log, views = run(
        conflicts=(school, ministry), check_cite=ministry, statuses={school: DocStatus.AMENDED},
    )
    assert [view.round for view in views] == [1]
    assert report.overall == Verdict.PASS
    assert report.items[0].confidence == Confidence.MEDIUM
    assert report.items[0].cites == [ministry]
    assert any("C1" in entry.note and school in entry.note and ministry in entry.note for entry in log)


def test_resolved_conflict_without_preferred_evidence_cannot_converge(review_scenario):
    run, item_id, _, ministry = review_scenario
    school = "SCH-IMPL-20250501:第4點"
    report, _, views = run(conflicts=(school, ministry), outcomes=(Verdict.PASS, Verdict.PASS))
    assert [view.round for view in views] == [1, 2]
    assert report.human_review_items == [item_id]
    assert report.items[0].confidence == Confidence.LOW
    assert "優先條文" in report.items[0].reason


@pytest.mark.parametrize("incomplete_source", ["overall", "item"])
@pytest.mark.parametrize("recovers", [True, False])
def test_incomplete_checker_agreement_requires_followup(review_scenario, incomplete_source, recovers):
    run, item_id, _, _ = review_scenario
    options = (
        {"completeness": (False, recovers)} if incomplete_source == "overall"
        else {"error_types": (ErrorType.INCOMPLETE, ErrorType.NONE if recovers else ErrorType.INCOMPLETE)}
    )
    report, _, views = run(outcomes=(Verdict.PASS, Verdict.PASS), **options)
    assert [view.round for view in views] == [1, 2]
    assert views[1].dispute_cards[0].item_id == item_id
    assert report.overall == (Verdict.PASS if recovers else Verdict.DISPUTED)
    assert report.items[0].confidence == (Confidence.MEDIUM if recovers else Confidence.LOW)
    assert report.human_review_items == ([] if recovers else [item_id])


def test_identical_mixed_level_cites_are_not_a_version_dispute(review_scenario):
    run, _, _, ministry = review_scenario
    school = "SCH-IMPL-20250501:第4點"
    _, _, views = run(
        exec_cites=[school, ministry], check_cite=ministry, added_cites=[school],
        outcomes=(Verdict.FAIL, Verdict.PASS),
    )
    assert views[1].dispute_cards[0].diff_type == DiffType.ARTICLE


@pytest.mark.parametrize(("item_type", "rule_cite", "missing_docs", "expected"), [
    (ItemType.THRESHOLD, "SCH-IMPL-20250501:第4點", [], Verdict.FAIL),
    (ItemType.THRESHOLD, "SCH-IMPL-20250501:第99點", [], Verdict.DISPUTED),
    (ItemType.DOCUMENT, "SCH-IMPL-20250501:第4點", ["CONTRACT"], Verdict.INSUFFICIENT),
])
def test_invalid_agent_cite_does_not_override_program_evidence(
    review_scenario, item_type, rule_cite, missing_docs, expected,
):
    run, _, _, _ = review_scenario
    report, _, views = run(
        item_type=item_type, rule_cite=rule_cite, missing_docs=missing_docs, check_cite="格式錯誤",
    )
    assert [view.round for view in views] == [1]
    assert report.overall == expected
    assert report.missing_docs == missing_docs
    assert report.items[0].confidence == (
        Confidence.LOW if expected == Verdict.DISPUTED else Confidence.MEDIUM
    )


def test_unresolved_conflict_goes_directly_to_human(review_scenario):
    run, item_id, _, _ = review_scenario
    cites = ("SCH-IMPL-20250501:第9點第1款", "DEPT-IMPL-20141008:第4條")
    report, log, views = run(
        outcomes=(Verdict.FAIL,), conflicts=cites, check_cite=cites[1], search_status=(False,),
    )
    assert [view.round for view in views] == [1]
    assert report.human_review_items == [item_id]
    assert report.items[0].cites == list(cites)
    assert report.items[0].confidence == Confidence.LOW
    note = next(entry.note for entry in log if entry.node == "adjudicate")
    assert "查核代理檢索工具故障" in note
    assert f"{item_id} 轉人工：規章衝突" in note


def test_cross_level_department_conflict_cannot_be_auto_resolved(monkeypatch, review_scenario):
    run, item_id, _, _ = review_scenario
    school, department = "SCH-IMPL-20250501:第9點第1款", "DEPT-IMPL-20141008:第4條"
    monkeypatch.setattr(fakes, "rule_precedence", lambda cites: PrecedenceResult(
        cites=cites, preferred=school, basis="HIGHER_LEVEL", status="resolved",
    ))
    report, _, views = run(conflicts=(school, department), exec_cites=[school], check_cite=school)
    assert [view.round for view in views] == [1]
    assert report.human_review_items == [item_id]
    assert report.items[0].cites == [school, department]


@pytest.mark.parametrize("search_ok", [True, False, None])
def test_combined_threshold_failure_and_missing_document_keep_distinct_results(monkeypatch, search_ok):
    case = fakes.load_case("N02")
    contract = next(item for item in fakes.load_case("S2").items if item.type == ItemType.DOCUMENT)
    case = case.model_copy(update={"items": [case.items[0], contract], "attachments": []})

    def executor(view, tools):
        return ExecOutput(claims=[
            Claim(item_id=item.item_id, verdict=Verdict.PASS, cites=["格式錯誤"])
            for item in view.case.items
        ])

    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "run_executor", executor)
    original_checker = fakes.run_checker

    def checker(view, tools):
        output = original_checker(view, tools)
        return output.model_copy(update={"search_ok": search_ok})

    monkeypatch.setattr(fakes, "run_checker", checker)
    report, log = review_case(case.raw_text, case.case_id, use_fakes=ALL_FAKES)

    assert report.overall == Verdict.FAIL
    assert [item.verdict for item in report.items] == [Verdict.FAIL, Verdict.INSUFFICIENT]
    assert report.missing_docs == ["CONTRACT"]
    assert report.human_review_items == []
    assert any("代理錯誤" in entry.note for entry in log)
    assert sum(entry.node == "checker" for entry in log) == 1


def test_same_series_versions_create_version_dispute(monkeypatch, review_scenario):
    run, _, _, _ = review_scenario
    older_id = "SCH-IMPL-OLDER-TEST"
    newer_id = "SCH-IMPL-20250501"
    newer = next(doc for doc in fakes.load_documents() if doc.doc_id == newer_id)
    monkeypatch.setattr(fakes, "load_documents", lambda: [
        newer.model_copy(update={"supersedes": [older_id]}),
        newer.model_copy(update={"doc_id": older_id, "supersedes": []}),
    ])
    _, _, views = run(outcomes=(Verdict.FAIL, Verdict.PASS), check_cite=f"{older_id}:第4點")
    assert views[1].dispute_cards[0].diff_type == DiffType.VERSION


def test_interactive_review_pauses_and_resumes_without_replaying_agents(monkeypatch):
    case = fakes.load_case("S2")
    original_executor, original_checker = fakes.run_executor, fakes.run_checker
    executed = []
    checked = []

    def executor(view, tools):
        executed.append(view.case.case_id)
        return original_executor(view, tools)

    def checker(view, tools):
        checked.append(view.round)
        return original_checker(view, tools)

    monkeypatch.setattr(fakes, "run_executor", executor)
    monkeypatch.setattr(fakes, "run_checker", checker)
    session = InteractiveReview(case.raw_text, case.case_id, ALL_FAKES)
    pause = session.start()
    assert pause["case_id"] == "S2"
    assert "規章衝突" in pause["human_review_items"]["R_INSURANCE"]
    rounds_before_resume = checked.copy()
    report, log = session.resume()

    assert report.preliminary
    assert executed == ["S2"]
    assert checked == rounds_before_resume
    assert [entry.node for entry in log[-2:]] == ["human_review", "finalize"]
    assert log[-2].tool == "interrupt"
    assert log[-2].llm_calls == 0
    assert "R_INSURANCE" in log[-2].note
    with pytest.raises(RuntimeError, match="未暫停"):
        session.resume()


def test_evaluation_with_disputes_and_interactive_without_disputes_do_not_pause(monkeypatch):
    def unexpected_interrupt(_):
        pytest.fail("此案件及模式應直接完成")

    monkeypatch.setattr("module_f_graph.graph.interrupt", unexpected_interrupt)
    disputed = fakes.load_case("D01")
    report, log = review_case(disputed.raw_text, disputed.case_id, ALL_FAKES)
    assert report.human_review_items
    assert log[-1].node == "finalize"

    clear = fakes.load_case("N02")
    report, log = InteractiveReview(clear.raw_text, clear.case_id, ALL_FAKES).start()
    assert report.overall == Verdict.FAIL
    assert not report.human_review_items
    assert log[-1].node == "finalize"


def test_node_llm_counts_use_local_deltas_without_recording_application_text(monkeypatch):
    case = fakes.load_case("N02")
    original_extract, original_executor = fakes.case_extract, fakes.run_executor
    old_call = {"kind": "先前案件", "in": 10, "out": 3, "sec": 0.1}
    monkeypatch.setattr(llm, "CALLS", [old_call])

    def extract(raw_text, case_id):
        llm.CALLS.append({"kind": "前處理", "in": 3, "out": 1, "sec": 0.1})
        return original_extract(raw_text, case_id)

    def executor(view, tools):
        llm.CALLS.extend([{"kind": "執行代理", "in": 4, "out": 2, "sec": 0.1}] * 2)
        return original_executor(view, tools)

    monkeypatch.setattr(fakes, "case_extract", extract)
    monkeypatch.setattr(fakes, "run_executor", executor)
    _, log = review_case(case.raw_text, case.case_id, ALL_FAKES)

    assert {entry.node: entry.llm_calls for entry in log if entry.llm_calls} == {
        "preprocess": 1, "executor": 2,
    }
    assert sum(entry.llm_calls for entry in log) == len(llm.CALLS) - 1 == 3
    assert log[0].input_summary == f"raw_text={len(case.raw_text)} 字"
    assert "N02" in log[0].output_summary
    assert all(case.raw_text not in entry.model_dump_json() for entry in log)


def test_missing_fields_reach_report_and_survive_unverified_citation(monkeypatch):
    case = fakes.load_case("M01")
    case = case.model_copy(update={"items": [
        *case.items[:2], CaseItem(item_id="R_DEPT_SCHEDULE", type=ItemType.THRESHOLD),
    ]})
    original, verify = fakes.rule_check, fakes.citation_verify
    handbook = "DEPT-HANDBOOK-20170101:p3"

    def rule_check(current, item_id):
        if item_id == "R_DEPT_SCHEDULE":
            return RuleCheckResult(item_id=item_id, applicable=True, cites=[handbook],
                                   missing_fields=["credits", "days_per_week"])
        return original(current, item_id)

    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "rule_check", rule_check)
    monkeypatch.setattr(fakes, "citation_verify", lambda cite: verify(cite).model_copy(
        update={"exists": True, "status": DocStatus.UNVERIFIED}) if cite == handbook else verify(cite))
    report, _ = review_case(case.raw_text, "M01", ALL_FAKES)
    items = {item.item_id: item for item in report.items}

    assert report.missing_fields == ["credits", "hours", "days_per_week"]
    assert items["R_HOURS_PER_CREDIT"].missing_fields == ["credits", "hours"]
    assert items["R_HOURS_PER_CREDIT"].verdict == Verdict.INSUFFICIENT
    schedule = items["R_DEPT_SCHEDULE"]
    assert schedule.verdict == Verdict.DISPUTED
    assert "缺少審查資料：credits、days_per_week" in schedule.reason and "效力待確認" in schedule.reason
    assert report_render(report, case)


def test_dispute_card_carries_checker_open_facts(monkeypatch):
    """查核代理第一輪的疑點要寫進爭點卡交給第二輪；執行代理的內容不在裡面。"""
    case = fakes.load_case("N02")
    item = case.items[0].model_copy(update={"type": ItemType.RULE_TEXT})
    cite, views = "SCH-IMPL-20250501:第4點", []

    def checker(view, tools):
        views.append(view)
        first = view.round == 1
        return CheckOutput(completeness_ok=True, search_ok=True, reviews=[Review(
            item_id=item.item_id, agrees=not first, cites=[cite],
            verdict=Verdict.INSUFFICIENT if first else Verdict.PASS,
            open_facts=["F1. 查核疑點"] if first else [])])

    monkeypatch.setattr(fakes, "case_extract", lambda *_: case.model_copy(update={"items": [item]}))
    monkeypatch.setattr(fakes, "rule_check", lambda *_: RuleCheckResult(
        item_id=item.item_id, applicable=True, cites=[cite]))
    monkeypatch.setattr(fakes, "rule_conflict", lambda *_: [])
    monkeypatch.setattr(fakes, "run_executor", lambda *_: ExecOutput(
        claims=[Claim(item_id=item.item_id, verdict=Verdict.PASS, cites=[cite], reasoning="執行理由")]))
    monkeypatch.setattr(fakes, "run_checker", checker)
    review_case(case.raw_text, case.case_id, use_fakes=ALL_FAKES)
    assert [view.round for view in views] == [1, 2]
    assert views[1].dispute_cards[0].open_facts == ["F1. 查核疑點"]
    assert "執行理由" not in views[1].model_dump_json()
