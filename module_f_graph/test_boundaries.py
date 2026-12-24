"""驗證代理引用、檢索範圍與人工覆核日誌的邊界。"""

import pytest

from common.contracts import CheckOutput, Claim, ExecOutput, ItemType, ResolveResult, Review, Verdict
from module_f_graph.citations import clean_cites
from module_f_graph.graph import review_case
from stubs import fakes


_ALL_FAKES = set("ABCDE")
_SCHOOL = "SCH-IMPL-20260423"
_VALID_CITE = f"{_SCHOOL}:第4點"


@pytest.mark.parametrize("bad_source", ["executor", "checker", "both"])
def test_malformed_agent_citations_never_reach_checker(monkeypatch, bad_source):
    case = fakes.load_case("N02")
    item = case.items[0].model_copy(update={"type": ItemType.RULE_TEXT})
    case = case.model_copy(update={"items": [item]})
    exec_private = "執行代理私有檢索片段"
    check_private = "查核代理自由文字"
    observed = []

    def executor(view, tools):
        cites = [f"{_SCHOOL}：第 四 點"]
        if bad_source != "checker":
            cites.extend([exec_private, f"{_VALID_CITE}{exec_private}"])
        return ExecOutput(claims=[Claim(
            item_id=item.item_id, verdict=Verdict.PASS,
            cites=cites,
        )])

    def checker(view, tools):
        observed.append(view)
        return CheckOutput(completeness_ok=True, reviews=[Review(
            item_id=item.item_id, verdict=Verdict.PASS, agrees=True,
            cites=[_VALID_CITE],
            added_cites=[f"{_SCHOOL}:{check_private}"] if bad_source != "executor" else [],
        )])

    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "run_executor", executor)
    monkeypatch.setattr(fakes, "run_checker", checker)

    report, log = review_case(case.raw_text, case.case_id, _ALL_FAKES)
    assert [view.round for view in observed] == [1, 2]
    for view in observed:
        assert exec_private not in view.model_dump_json()
        assert check_private not in view.model_dump_json()
        assert view.exec_claims[0].cites == [_VALID_CITE]
    card, = observed[1].dispute_cards
    assert card.exec_cites == card.check_cites == [_VALID_CITE]
    assert report.overall == Verdict.DISPUTED
    assert "引用格式錯誤" in report.items[0].reason
    assert any("引用格式錯誤" in entry.note for entry in log)


def test_citation_boundary_preserves_page_faq_and_subarticle_formats():
    doc = "MOE-LAW-COOP-20250623"
    cites, rejected = clean_cites([
        f"{doc}:第六條之一第一項第三款",
        f"{doc}:第6-1條第1項第3款",
        f"{_SCHOOL}:p1",
        f"{_SCHOOL}:Q12",
        "UNREGISTERED-DOCUMENT:第1條",
    ], {doc, _SCHOOL})

    assert rejected
    assert cites == [f"{doc}:第6-1條第1項第3款", f"{_SCHOOL}:p1", f"{_SCHOOL}:Q12"]


def test_executor_cannot_override_applicable_document_scope(monkeypatch):
    case = fakes.load_case("N02")
    original_executor = fakes.run_executor
    unexpected_docs = []

    def executor(view, tools):
        search = tools["regs_search"]
        try:
            hits = search("實習", doc_ids=["MOE-LAW-COOP-20250623"], k=1)
        except TypeError:
            hits = search("實習", k=1)
        assert hits
        unexpected_docs.extend(hit.doc_id for hit in hits if hit.doc_id != _SCHOOL)
        return original_executor(view, tools)

    monkeypatch.setattr(fakes, "rule_resolve", lambda _: ResolveResult(applicable_doc_ids=[_SCHOOL]))
    monkeypatch.setattr(fakes, "run_executor", executor)
    review_case(case.raw_text, case.case_id, _ALL_FAKES)
    assert unexpected_docs == []


def test_human_review_log_excludes_agent_feedback_and_application_text(monkeypatch):
    case = fakes.load_case("N02")
    item = case.items[0].model_copy(update={"type": ItemType.RULE_TEXT})
    case = case.model_copy(update={"items": [item]})
    feedback = f"代理私有回饋：{case.raw_text}"

    def executor(view, tools):
        return ExecOutput(claims=[Claim(item_id=item.item_id, verdict=Verdict.DISPUTED, cites=[_VALID_CITE])])

    def checker(view, tools):
        return CheckOutput(completeness_ok=True, reviews=[Review(
            item_id=item.item_id, verdict=Verdict.DISPUTED, agrees=True,
            cites=[_VALID_CITE], feedback=feedback,
        )])

    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "run_executor", executor)
    monkeypatch.setattr(fakes, "run_checker", checker)

    report, log = review_case(case.raw_text, case.case_id, _ALL_FAKES)
    assert report.human_review_items == [item.item_id]
    assert any(item.item_id in entry.note for entry in log)
    assert all("代理私有回饋" not in entry.note and case.raw_text not in entry.note for entry in log)
