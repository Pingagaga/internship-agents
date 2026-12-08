"""E 查核代理的單元測試（用 stubs.fakes 的工具；LLM 一律用 monkeypatch 替換，不呼叫真模型）。

測試檔放在 module_e_check/tests/：這裡是測試程式，不是查核代理本身，
import stubs 只為了取得假工具傳給 run_checker；查核代理（module_e_check/*.py）仍不 import 任何其他模組。

執行：python -m pytest module_e_check/tests -q
"""
from __future__ import annotations

import pytest

from common.contracts import (CheckOutput, CheckView, ClaimSummary, ErrorType, ItemType, Verdict)
from module_e_check import checker as chk_mod
from module_e_check.checker import run_checker
from stubs import fakes


def _view(cid: str, claims: list[ClaimSummary], round_: int = 1, cards=None) -> CheckView:
    case = fakes.load_case(cid)
    ids = fakes.rule_resolve(case).applicable_doc_ids
    return CheckView(case=case, applicable_doc_ids=ids, conflicts=fakes.rule_conflict(case, ids),
                     rule_results=[fakes.rule_check(case, it.item_id) for it in case.items],
                     exec_claims=claims, dispute_cards=cards or [], round=round_)


def _tools(with_rule_check: bool = True) -> dict:
    t = {"regs_search_full": fakes.regs_search_full, "citation_verify": fakes.citation_verify}
    if with_rule_check:
        t["rule_check"] = fakes.rule_check
    return t


def _no_llm(monkeypatch):
    """模擬沒有金鑰：LLM 呼叫一律丟出錯誤。"""
    def boom(*a, **kw):
        raise ValueError("找不到 GOOGLE_API_KEY")
    monkeypatch.setattr(chk_mod, "llm", boom, raising=False)


def _rev(out: CheckOutput, item_id: str):
    return next(r for r in out.reviews if r.item_id == item_id)


# ───── 第一層：完整性 ─────
def test_missing_claim_gets_incomplete_review(monkeypatch):
    _no_llm(monkeypatch)
    claims = [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.FAIL, cites=["SCH-IMPL-20250501:第4點"])]
    out = run_checker(_view("N02", claims), _tools())
    assert out.completeness_ok is False
    r = _rev(out, "R_HOURS_PER_TERM")
    assert r.error_type == ErrorType.INCOMPLETE and r.agrees is False


def test_claim_without_cite_is_incomplete(monkeypatch):
    _no_llm(monkeypatch)
    claims = [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.FAIL, cites=[]),
              ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"])]
    out = run_checker(_view("N02", claims), _tools())
    assert out.completeness_ok is False
    assert _rev(out, "R_HOURS_PER_CREDIT").error_type == ErrorType.INCOMPLETE


def test_all_correct_agrees(monkeypatch):
    _no_llm(monkeypatch)
    claims = [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.FAIL, cites=["SCH-IMPL-20250501:第4點"]),
              ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"])]
    out = run_checker(_view("N02", claims), _tools())
    assert out.completeness_ok is True
    assert all(r.agrees and r.error_type == ErrorType.NONE for r in out.reviews)


# ───── 第二層 a：條號查核 ─────
def test_nonexistent_cite_is_wrong_article(monkeypatch):
    _no_llm(monkeypatch)
    claims = [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.FAIL, cites=["SCH-IMPL-20250501:第99點"]),
              ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"])]
    out = run_checker(_view("N02", claims), _tools())
    r = _rev(out, "R_HOURS_PER_CREDIT")
    assert r.error_type == ErrorType.WRONG_ARTICLE and not r.agrees
    assert "SCH-IMPL-20250501:第99點" not in r.cites
    assert "第99點" not in "".join(r.added_cites)


def test_cite_spelling_is_normalized(monkeypatch):
    _no_llm(monkeypatch)
    claims = [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.FAIL, cites=["SCH-IMPL-20250501:第 四 點"]),
              ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第四點"])]
    out = run_checker(_view("N02", claims), _tools())
    assert all(r.agrees for r in out.reviews)


# ───── 第二層 b：數值查核（驗收：N02 錯誤主張）─────
def test_N02_wrong_pass_is_wrong_value(monkeypatch):
    _no_llm(monkeypatch)
    claims = [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"]),
              ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"])]
    out = run_checker(_view("N02", claims), _tools())
    r = _rev(out, "R_HOURS_PER_CREDIT")
    assert r.agrees is False and r.error_type == ErrorType.WRONG_VALUE
    assert r.verdict == Verdict.FAIL and "480" in r.feedback


def test_N02_without_rule_check_does_not_use_view_rule_results(monkeypatch):
    """消融：tools 沒有 rule_check 時，不可偷用 view.rule_results 判出 WRONG_VALUE。"""
    _no_llm(monkeypatch)
    claims = [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"]),
              ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"])]
    out = run_checker(_view("N02", claims), _tools(with_rule_check=False))
    assert _rev(out, "R_HOURS_PER_CREDIT").error_type != ErrorType.WRONG_VALUE


# ───── 衝突（驗收：S2 保險只引系級）─────
def _s2_claims(ins_cites=("DEPT-IMPL-20141008:第4條",), ins_verdict=Verdict.PASS):
    case = fakes.load_case("S2")
    out = []
    for it in case.items:
        if it.item_id == "R_INSURANCE":
            out.append(ClaimSummary(item_id=it.item_id, verdict=ins_verdict, cites=list(ins_cites)))
        else:
            out.append(ClaimSummary(item_id=it.item_id, verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"]))
    return out


def test_S2_dept_only_insurance_is_disputed(monkeypatch):
    _no_llm(monkeypatch)
    out = run_checker(_view("S2", _s2_claims()), _tools())
    r = _rev(out, "R_INSURANCE")
    assert r.verdict == Verdict.DISPUTED and r.agrees is False
    assert r.error_type == ErrorType.INCOMPLETE
    assert "SCH-IMPL-20250501:第9點第1款" in r.added_cites
    assert "DEPT-IMPL-20141008:第4條" in r.cites and "SCH-IMPL-20250501:第9點第1款" in r.cites
    assert out.completeness_ok is False
    assert "無效" not in r.feedback and "失效" not in r.feedback


def test_S2_disputed_with_both_sides_agrees(monkeypatch):
    _no_llm(monkeypatch)
    claims = _s2_claims(ins_cites=("DEPT-IMPL-20141008:第4條", "SCH-IMPL-20250501:第9點第1款"),
                        ins_verdict=Verdict.DISPUTED)
    out = run_checker(_view("S2", claims), _tools())
    r = _rev(out, "R_INSURANCE")
    assert r.agrees is True and r.verdict == Verdict.DISPUTED and r.error_type == ErrorType.NONE


# ───── 工具缺失 ─────
def test_no_search_tool_still_works(monkeypatch):
    _no_llm(monkeypatch)
    tools = {"citation_verify": fakes.citation_verify}
    out = run_checker(_view("D01", _s2_claims()[:0] + [
        ClaimSummary(item_id="R_EMPLOYMENT_NATURE", verdict=Verdict.DISPUTED,
                     cites=["MOE-LAW-COOP-20250623:第6-1條第1項第3款"]),
        ClaimSummary(item_id="R_INSURANCE", verdict=Verdict.PASS,
                     cites=["MOE-LAW-COOP-20250623:第6-1條第1項第3款"])]), tools)
    assert {r.item_id for r in out.reviews} == {"R_EMPLOYMENT_NATURE", "R_INSURANCE"}
