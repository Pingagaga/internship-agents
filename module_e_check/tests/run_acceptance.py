"""E 查核代理驗收腳本：跑 PROMPTS.md【E】的三個驗收項目並印出結果。

用法（在 repo 根目錄）：
    python -m module_e_check.tests.run_acceptance          # 用 stubs.fakes 的工具
    python -m module_e_check.tests.run_acceptance --real   # A、B 完成後改用真工具
有 GOOGLE_API_KEY 時會真的呼叫 LLM（每個情境每輪 ≤2 次）；沒有就只跑程式查核。

此檔在 tests/ 子資料夾：它是測試工具，不是查核代理本身，所以可以 import 其他模組來組 tools。
"""
from __future__ import annotations

import sys

from common import llm as llm_mod
from common.contracts import CheckView, ClaimSummary, Verdict
from module_e_check.checker import run_checker
from stubs import fakes


def _tools(real: bool, with_rule_check: bool = True) -> dict:
    if real:
        from module_a_corpus.retriever import regs_search_full
        from module_b_rules.tools import citation_verify, rule_check
    else:
        regs_search_full, citation_verify, rule_check = (fakes.regs_search_full, fakes.citation_verify,
                                                         fakes.rule_check)
    t = {"regs_search_full": regs_search_full, "citation_verify": citation_verify}
    if with_rule_check:
        t["rule_check"] = rule_check
    return t


def _view(cid: str, claims: list[ClaimSummary], tools: dict) -> CheckView:
    case = fakes.load_case(cid)
    ids = fakes.rule_resolve(case).applicable_doc_ids
    rr = [tools["rule_check"](case, it.item_id) for it in case.items] if "rule_check" in tools else []
    return CheckView(case=case, applicable_doc_ids=ids, conflicts=fakes.rule_conflict(case, ids),
                     rule_results=rr, exec_claims=claims)


def _show(title: str, out, item_id: str) -> None:
    r = next(x for x in out.reviews if x.item_id == item_id)
    print(f"\n## {title}")
    print(f"- {item_id}：agrees={r.agrees}  verdict={r.verdict.value}  error_type={r.error_type.value}")
    print(f"- cites={r.cites}")
    print(f"- added_cites={r.added_cites}")
    print(f"- feedback={r.feedback}")
    print(f"- completeness_ok={out.completeness_ok}  snippet_ids={out.snippet_ids}")


def main(real: bool) -> None:
    print(f"# E 驗收（工具：{'真模組' if real else 'stubs.fakes'}）")
    n02 = [ClaimSummary(item_id="R_HOURS_PER_CREDIT", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"]),
           ClaimSummary(item_id="R_HOURS_PER_TERM", verdict=Verdict.PASS, cites=["SCH-IMPL-20250501:第4點"])]

    llm_mod.reset_calls()
    t = _tools(real)
    _show("1. N02 錯誤主張：R_HOURS_PER_CREDIT 判 PASS、只引 720 小時那句", run_checker(_view("N02", n02, t), t),
          "R_HOURS_PER_CREDIT")
    print(f"- LLM 呼叫次數：{len(llm_mod.CALLS)}")

    llm_mod.reset_calls()
    t = _tools(real, with_rule_check=False)
    # 比照 F 的無規則模式：CaseItem.question 改為中性說明（不含固定門檻答案）
    v = _view("N02", n02, t)
    neutral = {"R_HOURS_PER_CREDIT": "請查核每學分實習時數上限", "R_HOURS_PER_TERM": "請查核單學期實習總時數上限"}
    items = [it.model_copy(update={"question": neutral.get(it.item_id, it.question)}) for it in v.case.items]
    out = run_checker(v.model_copy(update={"case": v.case.model_copy(update={"items": items})}), t)
    _show("2. 消融：同一題拿掉 rule_check", out, "R_HOURS_PER_CREDIT")
    if real:
        from module_a_corpus.retriever import load_chunks
    else:
        load_chunks = fakes.load_chunks
    text = {c.chunk_id: c.text for c in load_chunks()}
    found = [cid for cid in out.snippet_ids if "八十小時" in text.get(cid, "") or "80 小時" in text.get(cid, "")]
    print(f"- 獨立檢索的片段中是否含每學分 80 小時規定：{found or '否'}")
    print(f"- LLM 呼叫次數：{len(llm_mod.CALLS)}")

    llm_mod.reset_calls()
    t = _tools(real)
    case = fakes.load_case("S2")
    s2 = [ClaimSummary(item_id=it.item_id, verdict=Verdict.PASS,
                       cites=["DEPT-IMPL-20141008:第4條"] if it.item_id == "R_INSURANCE" else ["SCH-IMPL-20250501:第4點"])
          for it in case.items]
    _show("3. S2：執行代理只引 DEPT-IMPL-20141008:第4條 判 PASS", run_checker(_view("S2", s2, t), t), "R_INSURANCE")
    print(f"- LLM 呼叫次數：{len(llm_mod.CALLS)}")


if __name__ == "__main__":
    main(real="--real" in sys.argv)
