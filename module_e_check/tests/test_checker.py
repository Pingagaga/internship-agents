"""E 查核代理的單元測試（用 stubs.fakes 的工具；LLM 一律用 monkeypatch 替換，不呼叫真模型）。

測試檔放在 module_e_check/tests/：這裡是測試程式，不是查核代理本身，
import stubs 只為了取得假工具傳給 run_checker；查核代理（module_e_check/*.py）仍不 import 任何其他模組。

執行：python -m pytest module_e_check/tests -q
"""
from __future__ import annotations

import pytest

from common.contracts import (CaseItem, CheckOutput, CheckView, ClaimSummary, ErrorType, ItemType, Verdict)
from module_e_check import llm_steps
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
    monkeypatch.setattr(llm_steps, "llm", boom)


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


# ───── LLM 路徑（用寫死回應的假 LLM，只測程式的處理邏輯）─────
import json as _json

from common.contracts import DiffType, DisputeCard


class ScriptedLLM:
    """依呼叫順序回傳預先寫好的字串，並記下收到的 prompt。"""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def __call__(self, prompt, kind="", max_new_tokens=1024, json_mode=False):
        self.prompts.append(prompt)
        r = self.responses.pop(0)
        return r if isinstance(r, str) else _json.dumps(r, ensure_ascii=False)


def _n02_wrong_claims():
    return [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"]),
            ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"])]


def test_llm_path_two_calls_and_post_checks(monkeypatch):
    fake = ScriptedLLM(
        {"queries": {"R_HOURS_PER_CREDIT": ["學分 時數 上限", "每學分 八十小時"],
                     "R_HOURS_PER_TERM": ["單一學期 時數", "七百二十小時"]}},
        {"reviews": [
            {"item_id": "R_HOURS_PER_CREDIT", "agrees": True, "verdict": "PASS",
             "cites": ["SCH-IMPL-20250501:第4點", "FAKE-DOC:第1條"], "error_type": "NONE",
             "feedback": "該規定已失效", "added_cites": ["FAKE-DOC:第2條"]},
            {"item_id": "R_HOURS_PER_TERM", "agrees": True, "verdict": "PASS",
             "cites": ["SCH-IMPL-20250501:第4點"], "error_type": "NONE", "feedback": "300 未超過 720",
             "added_cites": []}]})
    monkeypatch.setattr(llm_steps, "llm", fake)
    out = run_checker(_view("N02", _n02_wrong_claims()), _tools())
    assert len(fake.prompts) == 2, "每一輪 LLM 呼叫不超過 2 次"
    r = _rev(out, "R_HOURS_PER_CREDIT")
    # 門檻題以規則程式為準，LLM 說 PASS 也要改成 FAIL、WRONG_VALUE
    assert r.verdict == Verdict.FAIL and r.agrees is False and r.error_type == ErrorType.WRONG_VALUE
    # 捏造條號一律刪除
    assert not any(c.startswith("FAKE-DOC") for c in r.cites + r.added_cites)
    assert "失效" not in r.feedback
    assert out.snippet_ids and all("#" in s for s in out.snippet_ids)
    # 查詢 prompt 只含判定與條號，不含任何執行代理的理由欄位
    assert "reasoning" not in fake.prompts[0] and "key_facts" not in fake.prompts[0]


def test_llm_bad_json_falls_back_to_program(monkeypatch):
    fake = ScriptedLLM("不是 JSON", "還是不是 JSON")
    monkeypatch.setattr(llm_steps, "llm", fake)
    out = run_checker(_view("N02", _n02_wrong_claims()), _tools())
    assert len(fake.prompts) == 2
    r = _rev(out, "R_HOURS_PER_CREDIT")
    assert r.error_type == ErrorType.WRONG_VALUE and "僅程式查核" in r.feedback


def test_llm_fact_item_disputed(monkeypatch):
    fake = ScriptedLLM(
        {"queries": {}},
        {"reviews": [
            {"item_id": "R_EMPLOYMENT_NATURE", "agrees": False, "verdict": "DISPUTED",
             "cites": ["MOE-LAW-COOP-20250623:第6-1條第1項第3款"], "error_type": "FACT_MISREAD",
             "feedback": "契約寫非僱傭，但有接聽客服、KPI 考核、扣津貼等勞務事實，需人工認定。", "added_cites": []},
            {"item_id": "R_INSURANCE", "agrees": True, "verdict": "PASS",
             "cites": ["MOE-LAW-COOP-20250623:第6-1條第1項第3款"], "error_type": "NONE", "feedback": "",
             "added_cites": []}]})
    monkeypatch.setattr(llm_steps, "llm", fake)
    claims = [ClaimSummary(item_id="R_EMPLOYMENT_NATURE", verdict=Verdict.PASS,
                           cites=["MOE-CONTRACT-EMP-20231228:第5條"]),
              ClaimSummary(item_id="R_INSURANCE", verdict=Verdict.PASS,
                           cites=["MOE-LAW-COOP-20250623:第6-1條第1項第3款"])]
    out = run_checker(_view("D01", claims), _tools())
    r = _rev(out, "R_EMPLOYMENT_NATURE")
    assert r.verdict == Verdict.DISPUTED and r.agrees is False and r.error_type == ErrorType.FACT_MISREAD
    assert "MOE-LAW-COOP-20250623:第6-1條第1項第3款" in r.added_cites
    # LLM 沒給查詢 → 程式補足，每個要件仍是 2 個查詢
    assert "R_EMPLOYMENT_NATURE" in fake.prompts[1]


def test_round2_only_dispute_items(monkeypatch):
    fake = ScriptedLLM(
        {"queries": {"R_INSURANCE": ["實習 保險 新舊版本", "傷害保險 校級 系級 層級"]}},
        {"reviews": [{"item_id": "R_INSURANCE", "agrees": False, "verdict": "DISPUTED",
                      "cites": ["SCH-IMPL-20250501:第9點第1款"], "error_type": "INCOMPLETE",
                      "feedback": "系級與校級寫法衝突。", "added_cites": []}]})
    monkeypatch.setattr(llm_steps, "llm", fake)
    card = DisputeCard(item_id="R_INSURANCE", exec_verdict=Verdict.PASS, exec_cites=["DEPT-IMPL-20141008:第4條"],
                       check_verdict=Verdict.DISPUTED, check_cites=["SCH-IMPL-20250501:第9點第1款"],
                       diff_type=DiffType.VERSION, round=1)
    out = run_checker(_view("S2", _s2_claims(), round_=2, cards=[card]), _tools())
    assert [r.item_id for r in out.reviews] == ["R_INSURANCE"]
    assert len(fake.prompts) == 2
    assert "VERSION" in fake.prompts[0] and "第二輪" in fake.prompts[0]
    r = out.reviews[0]
    assert r.verdict == Verdict.DISPUTED
    assert {"DEPT-IMPL-20141008:第4條", "SCH-IMPL-20250501:第9點第1款"} <= set(r.cites)


def test_prompts_documented():
    """CHECK_PROMPT.md 必須收錄與程式相同的 prompt 原文。"""
    from pathlib import Path
    from module_e_check import prompts
    md = (Path(prompts.__file__).parent / "CHECK_PROMPT.md").read_text(encoding="utf-8")
    assert prompts.QUERY_PROMPT.strip() in md and prompts.JUDGE_PROMPT.strip() in md


def test_canon_cite_keeps_canonical_form():
    from module_e_check.program_checks import canon_cite
    assert canon_cite("MOE-LAW-COOP-20250623:第6-1條第1項第3款") == "MOE-LAW-COOP-20250623:第6-1條第1項第3款"
    assert canon_cite("MOE-LAW-COOP-20250623:第六條之一第一項第三款") == "MOE-LAW-COOP-20250623:第6-1條第1項第3款"
    assert canon_cite("MOE-FAQ-REVIEW-V3-20231228:Q12") == "MOE-FAQ-REVIEW-V3-20231228:Q12"


# ───── 檢索工具故障 vs 真的沒找到 ─────
def _s2_insurance_claim():
    return [ClaimSummary(item_id="R_INSURANCE", verdict=Verdict.PASS, cites=["DEPT-IMPL-20141008:第4條"])]


def _search_empty(query, k=5):
    return []


def _search_boom(query, k=5):
    raise RuntimeError("model not loaded")


def _with_search(search):
    t = {"citation_verify": fakes.citation_verify, "rule_check": fakes.rule_check}
    if search is not None:
        t["regs_search_full"] = search
    return t


def test_search_error_is_distinguished_from_empty(monkeypatch):
    _no_llm(monkeypatch)
    empty = _rev(run_checker(_view("S2", _s2_insurance_claim()), _with_search(_search_empty)), "R_INSURANCE")
    error = _rev(run_checker(_view("S2", _s2_insurance_claim()), _with_search(_search_boom)), "R_INSURANCE")
    missing = _rev(run_checker(_view("S2", _s2_insurance_claim()), _with_search(None)), "R_INSURANCE")
    assert "獨立檢索" not in empty.feedback
    assert "獨立檢索失敗" in error.feedback and "RuntimeError" in error.feedback
    assert "未提供檢索工具" in missing.feedback
    # 工具故障只加註，不改變程式查核的判定
    assert (error.verdict, error.agrees, error.error_type) == (empty.verdict, empty.agrees, empty.error_type)


def test_search_partial_failure_is_noted(monkeypatch):
    _no_llm(monkeypatch)
    calls = {"n": 0}

    def flaky(query, k=5):
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            raise TimeoutError("slow")
        return fakes.regs_search_full(query, k=k)

    out = run_checker(_view("S2", _s2_insurance_claim()), _with_search(flaky))
    r = _rev(out, "R_INSURANCE")
    assert "獨立檢索部分失敗" in r.feedback and out.snippet_ids


def test_search_failure_note_kept_when_llm_answers(monkeypatch):
    fake = ScriptedLLM(
        {"queries": {"R_INSURANCE": ["實習 保險 費用", "傷害保險 負擔"]}},
        {"reviews": [{"item_id": "R_INSURANCE", "agrees": False, "verdict": "DISPUTED",
                      "cites": ["DEPT-IMPL-20141008:第4條"], "error_type": "INCOMPLETE",
                      "feedback": "需列上位規定", "added_cites": []}]})
    monkeypatch.setattr(llm_steps, "llm", fake)
    out = run_checker(_view("S2", _s2_insurance_claim()), _with_search(_search_boom))
    r = _rev(out, "R_INSURANCE")
    assert "獨立檢索失敗" in r.feedback and "需列上位規定" in r.feedback
    # 判定 prompt 不可把工具故障說成「沒有檢索到片段」
    assert "檢索工具執行失敗" in fake.prompts[1] and "沒有檢索到片段" not in fake.prompts[1]


def test_empty_search_prompt_still_says_no_snippets(monkeypatch):
    fake = ScriptedLLM(
        {"queries": {"R_INSURANCE": ["實習 保險 費用", "傷害保險 負擔"]}},
        {"reviews": []})
    monkeypatch.setattr(llm_steps, "llm", fake)
    run_checker(_view("S2", _s2_insurance_claim()), _with_search(_search_empty))
    assert "沒有檢索到片段" in fake.prompts[1] and "檢索工具執行失敗" not in fake.prompts[1]


# ───── CheckOutput.search_ok（True：正常／False：任一查詢失敗／None：未執行檢索）─────
def test_search_ok_true_when_search_runs_even_if_empty(monkeypatch):
    _no_llm(monkeypatch)
    assert run_checker(_view("S2", _s2_insurance_claim()), _with_search(_search_empty)).search_ok is True
    assert run_checker(_view("S2", _s2_insurance_claim()), _tools()).search_ok is True


def test_search_ok_false_when_tool_raises(monkeypatch):
    _no_llm(monkeypatch)
    assert run_checker(_view("S2", _s2_insurance_claim()), _with_search(_search_boom)).search_ok is False


def test_search_ok_false_when_any_query_fails(monkeypatch):
    _no_llm(monkeypatch)
    calls = {"n": 0}

    def fail_once(query, k=5):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("slow")
        return fakes.regs_search_full(query, k=k)

    out = run_checker(_view("S2", _s2_insurance_claim()), _with_search(fail_once))
    assert out.search_ok is False and out.snippet_ids


def test_search_ok_none_when_no_tool(monkeypatch):
    _no_llm(monkeypatch)
    assert run_checker(_view("S2", _s2_insurance_claim()), _with_search(None)).search_ok is None


def test_search_ok_none_when_nothing_to_search(monkeypatch):
    _no_llm(monkeypatch)
    calls = {"n": 0}

    def counting(query, k=5):
        calls["n"] += 1
        return []

    # 案件沒有任何要件、執行代理也沒有判定 → 沒有要查核的要件 → 沒有執行檢索
    view = _view("S2", [])
    view = view.model_copy(update={"case": view.case.model_copy(update={"items": []})})
    out = run_checker(view, _with_search(counting))
    assert calls["n"] == 0 and out.search_ok is None


# ───── 消融時判定 prompt 不可暗示數值已查核；LLM 錯誤原因要留下 ─────
def _n02_ablation_fake_llm():
    return ScriptedLLM(
        {"queries": {"R_HOURS_PER_CREDIT": ["每學分 時數 上限", "每學分 八十小時"],
                     "R_HOURS_PER_TERM": ["單一學期 時數", "七百二十小時"]}},
        {"reviews": []})


def test_judge_prompt_flags_missing_numeric_check(monkeypatch):
    fake = _n02_ablation_fake_llm()
    monkeypatch.setattr(llm_steps, "llm", fake)
    run_checker(_view("N02", _n02_wrong_claims()), _tools(with_rule_check=False))
    judge_prompt = fake.prompts[1]
    assert "未執行數值查核" in judge_prompt
    assert "程式查核未發現問題" not in judge_prompt


def test_judge_prompt_no_flag_when_rule_check_ran(monkeypatch):
    fake = _n02_ablation_fake_llm()
    monkeypatch.setattr(llm_steps, "llm", fake)
    run_checker(_view("N02", _n02_wrong_claims()), _tools())
    assert "未執行數值查核" not in fake.prompts[1]
    assert "規則程式計算" in fake.prompts[1]


def test_llm_error_reason_kept_in_feedback(monkeypatch):
    def rate_limited(*a, **kw):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")
    monkeypatch.setattr(llm_steps, "llm", rate_limited)
    out = run_checker(_view("N02", _n02_wrong_claims()), _tools())
    fb = _rev(out, "R_HOURS_PER_CREDIT").feedback
    assert "未執行 LLM 查核（僅程式查核" in fb and "429 RESOURCE_EXHAUSTED" in fb


def test_llm_error_reason_on_judge_call(monkeypatch):
    calls = {"n": 0}

    def fail_second(prompt, kind="", max_new_tokens=1024, json_mode=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return _json.dumps({"queries": {"R_HOURS_PER_CREDIT": ["a", "b"], "R_HOURS_PER_TERM": ["c", "d"]}})
        raise RuntimeError("503 UNAVAILABLE")
    monkeypatch.setattr(llm_steps, "llm", fail_second)
    out = run_checker(_view("N02", _n02_wrong_claims()), _tools())
    assert "503 UNAVAILABLE" in _rev(out, "R_HOURS_PER_CREDIT").feedback


@pytest.mark.parametrize("reply", ["error", "not_json", "item_missing", "bad_verdict"])
def test_judged_false_when_model_gives_no_verdict(monkeypatch, reply):
    """模型呼叫失敗、輸出無法解析、漏掉要件或判定代碼無效，都不能算已查核。"""
    calls = {"n": 0}

    def fake(prompt, kind="", max_new_tokens=1024, json_mode=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return _json.dumps({"queries": {"R_HOURS_PER_CREDIT": ["a", "b"], "R_HOURS_PER_TERM": ["c", "d"]}})
        if reply == "error":
            raise RuntimeError("503 UNAVAILABLE")
        if reply == "not_json":
            return "不是 JSON"
        first = {"item_id": "R_HOURS_PER_CREDIT", "verdict": "UNKNOWN" if reply == "bad_verdict" else "FAIL"}
        return _json.dumps({"reviews": [first] if reply == "bad_verdict" else []})

    monkeypatch.setattr(llm_steps, "llm", fake)
    out = run_checker(_view("N02", _n02_wrong_claims()), _tools())
    assert _rev(out, "R_HOURS_PER_CREDIT").judged is False


def test_judged_true_when_model_answers(monkeypatch):
    monkeypatch.setattr(llm_steps, "llm", ScriptedLLM(
        {"queries": {"R_HOURS_PER_CREDIT": ["a", "b"], "R_HOURS_PER_TERM": ["c", "d"]}},
        {"reviews": [{"item_id": "R_HOURS_PER_CREDIT", "verdict": "FAIL", "agrees": False}]}))
    out = run_checker(_view("N02", _n02_wrong_claims()), _tools())
    assert _rev(out, "R_HOURS_PER_CREDIT").judged is True
    assert _rev(out, "R_HOURS_PER_TERM").judged is False


# ───── 無規則消融：用 F 給的中性 CaseItem.question，不帶入固定門檻答案 ─────
_NEUTRAL_Q = {"R_HOURS_PER_CREDIT": "請查核每學分實習時數上限",
              "R_HOURS_PER_TERM": "請查核單學期實習總時數上限"}


def _neutral_n02_view():
    """模擬 F 的無規則模式：CaseItem.question 改為中性說明、不給 rule_results。"""
    v = _view("N02", _n02_wrong_claims())
    items = [it.model_copy(update={"question": _NEUTRAL_Q[it.item_id]}) for it in v.case.items]
    return v.model_copy(update={"case": v.case.model_copy(update={"items": items}), "rule_results": []})


def _leaks_threshold(text: str) -> bool:
    return any(x in text for x in ("80 小時", "80小時", "720 小時", "720小時", "至多 80", "不超過 720"))


def test_ablation_prompts_use_neutral_question(monkeypatch):
    fake = _n02_ablation_fake_llm()
    monkeypatch.setattr(llm_steps, "llm", fake)
    run_checker(_neutral_n02_view(), _tools(with_rule_check=False))
    query_prompt, judge_prompt = fake.prompts
    for p in (query_prompt, judge_prompt):
        assert "請查核每學分實習時數上限" in p and "請查核單學期實習總時數上限" in p
    assert not _leaks_threshold(query_prompt)
    # 判定 prompt 的「條號查核」區塊會附條文摘錄（那是證據），只檢查要件說明那幾行
    claim_lines = [l for l in judge_prompt.splitlines() if l.startswith("- R_HOURS_")]
    assert claim_lines and not any(_leaks_threshold(l) for l in claim_lines)


def test_ablation_fallback_queries_use_neutral_question(monkeypatch):
    _no_llm(monkeypatch)
    seen = []

    def recording(query, k=5):
        seen.append(query)
        return fakes.regs_search_full(query, k=k)

    tools = _tools(with_rule_check=False) | {"regs_search_full": recording}
    run_checker(_neutral_n02_view(), tools)
    assert seen and not any(_leaks_threshold(q) for q in seen)
    assert any("請查核每學分實習時數上限" in q for q in seen)


def test_full_mode_keeps_catalog_description(monkeypatch):
    """一般 full 模式（有 rule_check）維持原本行為：用 ITEM_CATALOG 的說明。"""
    fake = _n02_ablation_fake_llm()
    monkeypatch.setattr(llm_steps, "llm", fake)
    run_checker(_neutral_n02_view(), _tools())
    assert "每一學分實習時數至多 80 小時" in fake.prompts[0]


# ───── 「檢索工具正常執行」vs「已取得支持判定的實質證據」─────
_ORG, _ORG_CITE = "R_ORG_QUALIFICATION", "SCH-IMPL-20250501:第5點"
_NO_EVIDENCE = "未取得支持判定的獨立證據"


def _org_review(monkeypatch, llm_reply, hit_prefixes=(), cites=(_ORG_CITE,)):
    """只有一個條文判讀題；檢索固定回傳 cite 以 hit_prefixes 開頭的片段。"""
    case = fakes.load_case("N02").model_copy(
        update={"items": [CaseItem(item_id=_ORG, type=ItemType.RULE_TEXT, question="合作機構資格")]})
    view = CheckView(case=case, applicable_doc_ids=[],
                     exec_claims=[ClaimSummary(item_id=_ORG, verdict=Verdict.PASS, cites=[_ORG_CITE])])
    hits = [h for h in fakes.regs_search_full("合作機構", k=99) if h.cite.startswith(tuple(hit_prefixes))]
    assert bool(hits) == bool(hit_prefixes)
    if llm_reply:
        monkeypatch.setattr(llm_steps, "llm", ScriptedLLM({"queries": {}}, {"reviews": [
            {"item_id": _ORG, "agrees": True, "verdict": "PASS", "cites": list(cites),
             "error_type": "NONE", "feedback": "符合", "added_cites": [],
             "fact_checks": [{"fact": "F1. 依法登記", "cite": _ORG_CITE, "result": "符合"}]}]}))
    else:
        _no_llm(monkeypatch)
    out = run_checker(view, _with_search(lambda q, k=5: hits))
    assert out.search_ok is True          # 五種情況檢索工具都正常，單看 search_ok 分不出來
    return _rev(out, _ORG)


@pytest.mark.parametrize(("llm_reply", "hit_prefixes", "reason"), [
    (False, (), "沒有可用的檢索片段"),                      # 組員回報的情況
    (False, (_ORG_CITE,), "檢索片段未經 LLM 判讀"),      # 有片段但沒人讀，也不算證據
    (True, (), "沒有可用的檢索片段"),
    (True, ("MOE-LAW-COOP-20250623:",), "判定條號不在檢索片段中"),
])
def test_no_evidence_is_noted_even_when_search_ok(monkeypatch, llm_reply, hit_prefixes, reason):
    r = _org_review(monkeypatch, llm_reply, hit_prefixes)
    assert _NO_EVIDENCE in r.feedback and reason in r.feedback
    assert r.verdict == Verdict.PASS and r.agrees is True   # 只加註，不改判定


def test_evidence_when_llm_cites_own_snippet(monkeypatch):
    assert _NO_EVIDENCE not in _org_review(monkeypatch, True, (_ORG_CITE,)).feedback


def test_llm_without_cites_is_not_evidence(monkeypatch):
    assert "判定條號不在檢索片段中" in _org_review(monkeypatch, True, (_ORG_CITE,), cites=()).feedback


def test_rule_check_result_counts_as_evidence(monkeypatch):
    """門檻題由規則程式獨立重算，LLM 掛掉、零命中仍有實質依據。"""
    _no_llm(monkeypatch)
    out = run_checker(_view("N02", _n02_wrong_claims()), _with_search(_search_empty))
    assert all(_NO_EVIDENCE not in r.feedback for r in out.reviews)


# ───── 第二輪沒有 LLM 判定時，不可改為沿用執行代理的判定 ─────
def _round2_org(monkeypatch, llm, check_verdict=Verdict.FAIL):
    case = fakes.load_case("N02").model_copy(
        update={"items": [CaseItem(item_id=_ORG, type=ItemType.RULE_TEXT, question="合作機構資格")]})
    card = DisputeCard(item_id=_ORG, exec_verdict=Verdict.PASS, exec_cites=[_ORG_CITE],
                       check_verdict=check_verdict, check_cites=["SCH-IMPL-20250501:第4點", "FAKE-DOC:第1條"],
                       diff_type=DiffType.ARTICLE, round=1)
    view = CheckView(case=case, applicable_doc_ids=[], round=2, dispute_cards=[card],
                     exec_claims=[ClaimSummary(item_id=_ORG, verdict=Verdict.PASS, cites=[_ORG_CITE])])
    if llm is None:
        _no_llm(monkeypatch)
    else:
        monkeypatch.setattr(llm_steps, "llm", llm)
    return _rev(run_checker(view, _tools()), _ORG)


@pytest.mark.parametrize("replies", [
    None,                                                          # LLM 無法呼叫
    ({"queries": {}}, "不是 JSON"),                                 # 判定無法解析
    ({"queries": {}}, {"reviews": []}),                            # 漏掉此要件
    ({"queries": {}}, {"reviews": [{"item_id": _ORG, "agrees": True, "verdict": "??"}]}),  # 判定代碼不合法
])
def test_round2_without_llm_verdict_keeps_round1_verdict(monkeypatch, replies):
    r = _round2_org(monkeypatch, ScriptedLLM(*replies) if replies else None)
    assert r.verdict == Verdict.FAIL and r.agrees is False
    assert r.cites == ["SCH-IMPL-20250501:第4點"]                   # 上一輪條號仍要過 citation_verify
    assert "沿用上一輪查核判定" in r.feedback


def test_round2_without_llm_never_converges_on_same_verdict(monkeypatch):
    """上一輪判定相同但對條號有異議：沒有重查就不算解決爭點。"""
    r = _round2_org(monkeypatch, None, check_verdict=Verdict.PASS)
    assert r.verdict == Verdict.PASS and r.agrees is False


def test_round2_llm_can_still_change_verdict(monkeypatch):
    r = _round2_org(monkeypatch, ScriptedLLM({"queries": {}}, {"reviews": [
        {"item_id": _ORG, "agrees": True, "verdict": "PASS", "cites": [_ORG_CITE], "error_type": "NONE",
         "feedback": "重查後同意", "added_cites": [],
         "fact_checks": [{"fact": "F1. 依法登記", "cite": _ORG_CITE, "result": "符合"}]}]}))
    assert r.verdict == Verdict.PASS and r.agrees is True


# ───── 查詢紀錄：要件與來源 ─────
def _n02_claims():
    return [ClaimSummary(item_id=i, verdict=v, cites=["SCH-IMPL-20250501:第4點"])
            for i, v in (("R_HOURS_PER_CREDIT", Verdict.FAIL), ("R_HOURS_PER_TERM", Verdict.PASS))]


def _capture(tools):
    sent, search = [], tools["regs_search_full"]
    tools["regs_search_full"] = lambda q, k=5: sent.append(q) or search(q, k=k)
    return sent


def test_queries_report_llm_source_in_execution_order(monkeypatch):
    def fake(prompt, kind="", **kw):
        if kind == "查核-查詢":
            return _json.dumps({"queries": {"R_HOURS_PER_CREDIT": ["自寫查詢一", "自寫查詢二"],
                                            "R_HOURS_PER_TERM": ["自寫查詢三"]}}, ensure_ascii=False)
        return _json.dumps({"reviews": []})
    monkeypatch.setattr(llm_steps, "llm", fake)
    tools = _tools()
    sent = _capture(tools)
    out = run_checker(_view("N02", _n02_claims()), tools)
    assert [q.query for q in out.queries] == sent and len(sent) == 4
    # 模型少給一個查詢，由程式補上的那一筆不可記成代理自行產生
    assert [q.source for q in out.queries] == ["llm", "llm", "llm", "program"]


def test_queries_are_program_when_llm_down(monkeypatch):
    _no_llm(monkeypatch)
    out = run_checker(_view("N02", _n02_claims()), _tools())
    assert out.queries and {q.source for q in out.queries} == {"program"}


def test_queries_empty_when_no_search_tool(monkeypatch):
    _no_llm(monkeypatch)
    tools = _tools()
    del tools["regs_search_full"]
    assert run_checker(_view("N02", _n02_claims()), tools).queries == []


# ───── 條文判讀題：事實對照與判定不可矛盾 ─────
@pytest.mark.parametrize(("item_type", "result", "verdict", "agrees"), [
    (ItemType.RULE_TEXT, "待確認", Verdict.INSUFFICIENT, False),
    (ItemType.RULE_TEXT, "不符", Verdict.INSUFFICIENT, False),
    # 模型用詞不固定：不是「符合」就不可放行
    (ItemType.RULE_TEXT, "不符合", Verdict.INSUFFICIENT, False),
    (ItemType.RULE_TEXT, "需待確認", Verdict.INSUFFICIENT, False),
    (ItemType.RULE_TEXT, "部分符合", Verdict.INSUFFICIENT, False),
    (ItemType.RULE_TEXT, None, Verdict.INSUFFICIENT, False),
    (ItemType.RULE_TEXT, " 符合 ", Verdict.PASS, True),
    (ItemType.RULE_TEXT, "符合", Verdict.PASS, True),
    (ItemType.DOCUMENT, "待確認", Verdict.PASS, True),
])
def test_pass_must_match_fact_checks(monkeypatch, item_type, result, verdict, agrees):
    item, cite = "R_ORG_QUALIFICATION", "SCH-IMPL-20250501:第4點"

    def fake(prompt, kind="", **kw):
        if kind == "查核-查詢":
            return _json.dumps({"queries": {item: ["查詢一", "查詢二"]}}, ensure_ascii=False)
        return _json.dumps({"reviews": [{
            "item_id": item, "fact_checks": [{"fact": "F1. 測試事實", "cite": cite, "result": result}],
            "agrees": True, "verdict": "PASS", "cites": [cite], "error_type": "NONE", "feedback": "同意",
        }]}, ensure_ascii=False)
    monkeypatch.setattr(llm_steps, "llm", fake)
    view = _view("N02", [ClaimSummary(item_id=item, verdict=Verdict.PASS, cites=[cite])])
    view.case.items = [CaseItem(item_id=item, type=item_type)]
    review = _rev(run_checker(view, _tools()), item)
    assert (review.verdict, review.agrees) == (verdict, agrees)
    assert ("測試事實" in review.feedback) is (not agrees)
    assert cite in review.cites


@pytest.mark.parametrize("extra", [
    {}, {"fact_checks": []}, {"fact_checks": "符合"}, {"fact_checks": ["符合"]},
])
@pytest.mark.parametrize(("item_type", "verdict"), [
    (ItemType.RULE_TEXT, Verdict.INSUFFICIENT), (ItemType.DOCUMENT, Verdict.PASS),
])
def test_rule_text_pass_requires_fact_checks(monkeypatch, extra, item_type, verdict):
    """條文判讀題沒有列出可用的事實對照就判 PASS：視為沒有核對，不採 PASS。"""
    monkeypatch.setattr(llm_steps, "llm", ScriptedLLM({"queries": {}}, {"reviews": [
        {"item_id": _ORG, "agrees": True, "verdict": "PASS", "cites": [_ORG_CITE],
         "error_type": "NONE", "feedback": "同意", **extra}]}))
    view = _view("N02", [ClaimSummary(item_id=_ORG, verdict=Verdict.PASS, cites=[_ORG_CITE])])
    view.case.items = [CaseItem(item_id=_ORG, type=item_type)]
    r = _rev(run_checker(view, _tools()), _ORG)
    assert r.verdict == verdict and r.agrees is (verdict == Verdict.PASS)
    assert ("事實對照" in r.feedback) is (verdict != Verdict.PASS)


# ───── 漏填事實對照：先補填一次，不直接當成不同意 ─────
def _facts_reply(verdict="PASS", checks=None, **extra):
    return {"reviews": [{"item_id": _ORG, "agrees": verdict == "PASS", "verdict": verdict, "cites": [_ORG_CITE],
                         "error_type": "NONE" if verdict == "PASS" else "FACT_MISREAD", "feedback": "測試",
                         "fact_checks": checks or [], **extra}]}


def _run_facts(monkeypatch, *replies, tools=None):
    prompts, pending = [], list(replies)

    def fake(prompt, kind="", **kw):
        prompts.append((kind, prompt))
        reply = pending.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _json.dumps(reply, ensure_ascii=False)
    monkeypatch.setattr(llm_steps, "llm", fake)
    view = _view("N02", [ClaimSummary(item_id=_ORG, verdict=Verdict.PASS, cites=[_ORG_CITE]),
                         ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=[_ORG_CITE])])
    view.case.items = [CaseItem(item_id=_ORG, type=ItemType.RULE_TEXT),
                       CaseItem(item_id="R_HOURS_PER_TERM", type=ItemType.THRESHOLD)]
    return _rev(run_checker(view, tools or _tools()), _ORG), prompts


_FACT_OK = [{"fact": "F1. 依法登記", "cite": _ORG_CITE, "result": "符合"}]
_FACT_BAD = [{"fact": "F1. 學生自行尋覓", "cite": _ORG_CITE, "result": "不符"}]


@pytest.mark.parametrize(("refill", "verdict", "agrees"), [
    (_facts_reply(checks=_FACT_OK), Verdict.PASS, True),
    (_facts_reply("FAIL", _FACT_BAD), Verdict.FAIL, False),
    (_facts_reply(checks=_FACT_BAD), Verdict.INSUFFICIENT, False),      # 補填後仍要過事實檢查
    (_facts_reply(), Verdict.INSUFFICIENT, False),                      # 仍漏填：不放行
    ({"reviews": []}, Verdict.INSUFFICIENT, False),
    (RuntimeError("503"), Verdict.INSUFFICIENT, False),
])
def test_missing_fact_checks_are_refilled_once(monkeypatch, refill, verdict, agrees):
    r, prompts = _run_facts(monkeypatch, {"queries": {}}, _facts_reply(), refill)
    assert [k for k, _ in prompts] == ["查核-查詢", "查核-判定", "查核-補填"]
    assert (r.verdict, r.agrees) == (verdict, agrees)


def test_refill_asks_only_missing_item_but_keeps_all_snippets(monkeypatch):
    _, prompts = _run_facts(monkeypatch, {"queries": {}}, _facts_reply(), _facts_reply(checks=_FACT_OK))
    refill = prompts[2][1]
    assert f"item_id 必須是：{_ORG}\n" in refill
    assert "〔R_HOURS_PER_TERM〕" in refill                              # 片段可跨要件使用


@pytest.mark.parametrize("first", [_facts_reply(checks=_FACT_OK), _facts_reply("FAIL")])
def test_no_refill_when_not_needed(monkeypatch, first):
    _, prompts = _run_facts(monkeypatch, {"queries": {}}, first)
    assert len(prompts) == 2


def test_judge_prompt_contains_full_snippet(monkeypatch):
    """關鍵句可能在條文後段（SCH-IMPL-20250501#5 的「勿由學生自行尋覓」在第 362 字）。"""
    tools = _tools()
    hit = tools["regs_search_full"]("時數", k=1)[0]
    text = "前" * 2000 + "條文末句"
    tools["regs_search_full"] = lambda q, k=5: [hit.model_copy(update={"text": text})]
    _, prompts = _run_facts(monkeypatch, {"queries": {}}, _facts_reply(checks=_FACT_OK), tools=tools)
    assert text in prompts[1][1]


# ───── 案件事實由程式編號，要求逐條核對 ─────
_CASE_FACTS = ["依法登記", "系上還沒有評估這家公司"]


def _numbered(*rows):
    return [{"fact": f"{no} 事實", "cite": cite, "result": result} for no, cite, result in rows]


def _run_numbered(monkeypatch, *replies, facts=_CASE_FACTS):
    load = fakes.load_case

    def with_facts(cid):
        case = load(cid)
        case.internship.facts = list(facts)
        return case
    monkeypatch.setattr(fakes, "load_case", with_facts)
    return _run_facts(monkeypatch, {"queries": {}}, *replies)


_ALL_OK = _numbered(("F1.", _ORG_CITE, "符合"), ("F2.", "", "無關"))


def test_judge_prompt_lists_numbered_case_facts(monkeypatch):
    _, prompts = _run_numbered(monkeypatch, _facts_reply(checks=_ALL_OK))
    assert "F1. 依法登記\nF2. 系上還沒有評估這家公司" in prompts[1][1]


def test_irrelevant_fact_does_not_block_pass(monkeypatch):
    r, prompts = _run_numbered(monkeypatch, _facts_reply(checks=_ALL_OK))
    assert (r.verdict, r.agrees, len(prompts)) == (Verdict.PASS, True, 2)


@pytest.mark.parametrize("first", [
    _numbered(("F1.", _ORG_CITE, "符合")),                                      # 漏 F2（D07 的漏判方式）
    [{"fact": "依法登記", "cite": _ORG_CITE, "result": "符合"}],                   # 沒有編號
    _numbered(("F1.", "", "無關"), ("F2.", "", "無關")),                           # 全部無關＝沒有核對
    _numbered(("F1.", _ORG_CITE, "符合"), ("F12.", _ORG_CITE, "符合")),           # F12 不可當成 F1、F2
])
@pytest.mark.parametrize(("second", "verdict", "agrees"), [
    (_facts_reply(checks=_ALL_OK), Verdict.PASS, True),
    (_facts_reply("FAIL", _numbered(("F1.", _ORG_CITE, "符合"), ("F2.", _ORG_CITE, "不符"))), Verdict.FAIL, False),
    (RuntimeError("503"), Verdict.INSUFFICIENT, False),
])
def test_missing_number_is_refilled_once(monkeypatch, first, second, verdict, agrees):
    r, prompts = _run_numbered(monkeypatch, _facts_reply(checks=first), second)
    assert [k for k, _ in prompts][-1] == "查核-補填" and len(prompts) == 3
    assert (r.verdict, r.agrees) == (verdict, agrees)


def test_still_missing_number_is_named_in_feedback(monkeypatch):
    partial = _facts_reply(checks=_numbered(("F1.", _ORG_CITE, "符合")))
    r, _ = _run_numbered(monkeypatch, partial, partial)
    assert r.verdict == Verdict.INSUFFICIENT and "F2. 系上還沒有評估這家公司" in r.feedback


@pytest.mark.parametrize("first", [
    _facts_reply("FAIL", _numbered(("F2.", _ORG_CITE, "不符"))),      # 已判不符合：編號不全也不用補問
    _facts_reply(checks=_numbered(("F2.", _ORG_CITE, "不符"))),       # 已指出不符：補問可能把問題洗掉
])
def test_no_refill_when_problem_already_found(monkeypatch, first):
    r, prompts = _run_numbered(monkeypatch, first)
    assert len(prompts) == 2 and r.agrees is False and r.verdict != Verdict.PASS


def test_worse_refill_does_not_replace_first_answer(monkeypatch):
    first = _facts_reply(checks=_numbered(("F1.", _ORG_CITE, "符合")))
    r, _ = _run_numbered(monkeypatch, first, _facts_reply(checks=_numbered(("F9.", _ORG_CITE, "符合"))))
    assert r.verdict == Verdict.INSUFFICIENT and "F1." not in r.feedback


def test_several_cites_in_one_field_are_split(monkeypatch):
    """模型會在一格寫多個條號（以逗號或頓號分隔）。"""
    rows = _numbered(("F1.", _ORG_CITE, "符合"), ("F2.", f"{_ORG_CITE},DEPT-IMPL-20141008:第4條", "不符"))
    r, _ = _run_numbered(monkeypatch, _facts_reply(checks=rows))
    assert r.cites == [_ORG_CITE, "DEPT-IMPL-20141008:第4條"]


def test_full_width_number_is_accepted(monkeypatch):
    rows = _numbered(("Ｆ１．", _ORG_CITE, "符合"), ("F 2：", "", " 無關 "))
    r, prompts = _run_numbered(monkeypatch, _facts_reply(checks=rows))
    assert r.agrees is True and len(prompts) == 2


@pytest.mark.parametrize(("second", "verdict", "agrees"), [
    (_facts_reply(checks=_numbered(("F3.", _ORG_CITE, "符合"))), Verdict.PASS, True),
    (_facts_reply("FAIL", _numbered(("F3.", _ORG_CITE, "不符"))), Verdict.FAIL, False),
    (_facts_reply(checks=_numbered(("F3.", _ORG_CITE, "不符"))), Verdict.INSUFFICIENT, False),
])
def test_refill_may_answer_only_the_missing_number(monkeypatch, second, verdict, agrees):
    """補問時只回答漏掉的那一條：要和第一次的回答合併，不可整份丟掉。"""
    first = _facts_reply(checks=_numbered(("F1.", _ORG_CITE, "符合"), ("F2.", "", "無關")))
    r, _ = _run_numbered(monkeypatch, first, second, facts=["甲事實", "乙事實", "丙事實"])
    assert (r.verdict, r.agrees) == (verdict, agrees)
    assert "未核對" not in r.feedback


@pytest.mark.parametrize("rows", [
    _numbered(("F1.", _ORG_CITE, "符合。"), ("F2.", "", "「無關」")),
    _numbered(("【F1】", _ORG_CITE, "符合"), ("(F2)", "", "無關")),
    [{"fact": 1, "cite": _ORG_CITE, "result": "符合"}, {"fact": "2", "cite": "", "result": "無關"}],
    [{"fact": t, "cite": _ORG_CITE, "result": "符合"} for t in _CASE_FACTS],      # 照抄原文但沒寫編號
])
def test_format_differences_are_not_disagreement(monkeypatch, rows):
    r, prompts = _run_numbered(monkeypatch, _facts_reply(checks=rows))
    assert r.agrees is True and len(prompts) == 2


def test_leading_quantity_is_not_a_fact_number(monkeypatch):
    """「2 學分」開頭的數字不是編號。"""
    rows = _numbered(("F1.", _ORG_CITE, "符合")) + [{"fact": "2 學分", "cite": "", "result": "無關"}]
    _, prompts = _run_numbered(monkeypatch, _facts_reply(checks=rows), _facts_reply(checks=_ALL_OK))
    assert len(prompts) == 3


# ───────── 第二輪：上一輪的疑點必須回應 ─────────

def _round2(monkeypatch, checks, open_facts=("F2. 系上還沒有評估這家公司",), tools=None):
    """第一輪對 open_facts 有疑問，第二輪模型回答 checks 並判 PASS。"""
    prompts, pending = [], [{"queries": {}}, _facts_reply(checks=checks)]

    def fake(prompt, kind="", **kw):
        prompts.append((kind, prompt))
        return _json.dumps(pending.pop(0), ensure_ascii=False)
    monkeypatch.setattr(llm_steps, "llm", fake)
    card = DisputeCard(item_id=_ORG, exec_verdict=Verdict.PASS, exec_cites=[_ORG_CITE],
                       check_verdict=Verdict.INSUFFICIENT, check_cites=[_ORG_CITE],
                       diff_type=DiffType.ARTICLE, round=1, open_facts=list(open_facts))
    view = _view("N02", [ClaimSummary(item_id=_ORG, verdict=Verdict.PASS, cites=[_ORG_CITE])],
                 cards=[card], round_=2)
    view.case.items = [CaseItem(item_id=_ORG, type=ItemType.RULE_TEXT)]
    view.case.internship.facts = list(_CASE_FACTS)
    return _rev(run_checker(view, tools or _with_search(lambda q, k=5: _org_hits())), _ORG), prompts


def _org_hits():
    hits = [h for h in fakes.regs_search_full("合作機構", k=99) if h.cite.startswith(_ORG_CITE)]
    assert hits
    return hits


@pytest.mark.parametrize("result", ["不符", "待確認"])
@pytest.mark.parametrize("verdict", ["INSUFFICIENT", "FAIL"])
def test_first_round_reports_open_facts(monkeypatch, result, verdict):
    rows = _numbered(("F1.", _ORG_CITE, "符合"), ("F2.", _ORG_CITE, result))
    r, _ = _run_numbered(monkeypatch, _facts_reply(verdict, rows))
    assert r.open_facts == ["F2. 系上還沒有評估這家公司"]      # 用程式編號的原文，不用模型的改寫


def test_no_open_facts_when_all_settled(monkeypatch):
    r, _ = _run_numbered(monkeypatch, _facts_reply(checks=_ALL_OK))
    assert r.open_facts == []


@pytest.mark.parametrize("second", [
    ("F2.", "", "無關"),                              # D06：待確認直接改成無關
    ("F2.", _ORG_CITE, "無關"),
    ("F2.", "", "符合"),                              # 沒有條號
    ("F2.", "SCH-IMPL-20250501:第99點", "符合"),       # 條號不存在
    ("F2.", "SCH-IMPL-20250501:第4點", "符合"),        # 條號存在，但這一輪沒有取回
])
def test_second_round_cannot_drop_open_fact(monkeypatch, second):
    r, prompts = _round2(monkeypatch, _numbered(("F1.", _ORG_CITE, "符合"), second))
    assert (r.verdict, r.agrees) == (Verdict.INSUFFICIENT, False)
    assert "系上還沒有評估這家公司" in r.feedback and "上一輪" in r.feedback
    assert len(prompts) == 2                          # 不另外補問，避免超過呼叫上限


def test_second_round_can_settle_open_fact_with_retrieved_cite(monkeypatch):
    r, _ = _round2(monkeypatch, _numbered(("F1.", "", "無關"), ("F2.", _ORG_CITE, "符合")))
    assert (r.verdict, r.agrees) == (Verdict.PASS, True)


def test_second_round_conflicting_answers_do_not_settle(monkeypatch):
    rows = _numbered(("F1.", _ORG_CITE, "符合"), ("F2.", _ORG_CITE, "符合"), ("F2.", "", "無關"))
    r, _ = _round2(monkeypatch, rows)
    assert (r.verdict, r.agrees) == (Verdict.INSUFFICIENT, False)


def test_unnumbered_open_fact_needs_same_text(monkeypatch):
    """第一輪的疑點不在程式編號內時，用原文比對；對不到就不放行。"""
    r, _ = _round2(monkeypatch, _ALL_OK, open_facts=["公司地址不明"])
    assert (r.verdict, r.agrees) == (Verdict.INSUFFICIENT, False)


def test_second_round_prompts_show_open_facts(monkeypatch):
    _, prompts = _round2(monkeypatch, _ALL_OK)
    assert [k for k, _ in prompts] == ["查核-查詢", "查核-判定"]
    assert all("上一輪你認為不符或待確認的事實：F2. 系上還沒有評估這家公司" in p for _, p in prompts)
