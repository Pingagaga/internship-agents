"""E：查核代理（公開介面，簽名不可改）。
只能使用 tools 參數裡的工具；不得 import module_a_corpus、module_b_rules、module_d_exec、module_f_graph。

流程（兩層查核，參考 VerifiAgent）：
  第一層（程式）完整性 → 第二層 a 條號查核、b 數值查核（程式）
  → c 獨立檢索（LLM 產查詢、程式檢索）→ d 判定（LLM）→ 輸出後再驗一次條號。
第二輪（view.round == 2）只重查 dispute_cards 上的要件。
沒有 GOOGLE_API_KEY 或 LLM 失敗時，退回只用程式查核的結果，feedback 會註明；
第二輪則保留上一輪的查核判定，不改為同意。
"""
from __future__ import annotations

import re
import unicodedata
from typing import Mapping, Optional, Sequence

from common.contracts import (CheckOutput, CheckQuery, CheckView, ClaimSummary, DisputeCard, ErrorType,
                              ItemType, Review, SearchHit, Verdict)

from .llm_steps import LLMDown, fallback_queries, judge, make_queries, numbered_facts, run_search
from .program_checks import (CiteVerifier, ItemFinding, canon_cite, check_item, covers,
                             program_verdict, required_added, scrub)

# 事實編號：「F1.」「【F1】」「(F1)」，或整格只寫數字；「2 學分」這類開頭的數字不算
_FACT_NO = re.compile(r"[\s\[(【「]*F\s*(\d+)|\s*(\d+)\s*$", re.I)


def _targets(view: CheckView) -> list[str]:
    """本輪要查核的要件。第一輪：案件要件 ∪ 執行代理有判定的要件；第二輪：爭點卡上的要件。"""
    if view.round >= 2 and view.dispute_cards:
        ids = [d.item_id for d in view.dispute_cards]
    else:
        ids = [it.item_id for it in view.case.items] + [c.item_id for c in view.exec_claims]
    return list(dict.fromkeys(ids))


def evidence_gap(f: ItemFinding, llm_verdict: Optional[Verdict], llm_cites: list[str],
                 hits: Sequence[SearchHit]) -> str:
    """查核代理是否自己取得支持判定的證據：有 → 空字串；沒有 → 原因。

    與 search_ok（檢索工具有沒有正常執行）無關。只有兩種情況算有證據：
    規則程式算出結果；或 LLM 有判定，且判定條號出現在本要件自己檢索到的片段。
    條號查核只證明執行代理的條號存在、效力正常，不算支持判定的證據。
    """
    if f.rule_verdict is not None:
        return ""
    if not hits:
        return "沒有可用的檢索片段"
    if llm_verdict is None:
        return "檢索片段未經 LLM 判讀"
    if not any(covers(llm_cites, canon_cite(h.cite)) for h in hits if h.cite):
        return "判定條號不在檢索片段中"
    return ""


def listed_facts(llm_item: dict) -> list[dict]:
    """模型列出的事實對照；格式不對的項目不算。"""
    checks = llm_item.get("fact_checks")
    return [c for c in checks if isinstance(c, dict)] if isinstance(checks, list) else []


def _result(check: dict) -> str:
    """模型填的結果；去掉前後的標點與空白，避免「符合。」被當成不符合。"""
    return str(check.get("result") or "").strip(" \t\r\n。．.，,「」『』\"'")


def _fact_no(check: dict, facts: Mapping[int, str]) -> Optional[int]:
    """這筆回答對應的事實編號；沒寫編號但照抄事實原文也算。對不到回 None。"""
    text = unicodedata.normalize("NFKC", str(check.get("fact") or ""))
    m = _FACT_NO.match(text)
    if m:
        return int(m.group(1) or m.group(2))
    plain = "".join(text.split())
    return next((n for n, t in facts.items()
                 if "".join(unicodedata.normalize("NFKC", t).split()) == plain), None)


def missing_facts(llm_item: dict, facts: Mapping[int, str]) -> list[str]:
    """模型沒有回答的事實編號（facts 由程式編號）。"""
    answered = {_fact_no(c, facts) for c in listed_facts(llm_item)}
    return [f"F{n}. {text}" for n, text in facts.items() if n not in answered]


def open_facts(f: ItemFinding, llm_item: dict, facts: Mapping[int, str]) -> list[str]:
    """條文判讀題中，模型認為不符或待確認的事實；寫進爭點卡，第二輪必須回應。

    有編號的用程式編號的原文，不用模型的改寫；對不到編號的保留模型寫的文字。
    漏答的編號不算：那是沒有回答，不是有疑點。
    """
    if f.item_type != ItemType.RULE_TEXT:
        return []
    out = []
    for c in listed_facts(llm_item):
        if _result(c) in ("符合", "無關"):
            continue
        n = _fact_no(c, facts)
        out.append(f"F{n}. {facts[n]}" if n in facts else " ".join(str(c.get("fact") or "未載明").split()))
    return list(dict.fromkeys(out))


def _split_cites(cite: object) -> list[str]:
    return [c.strip() for c in re.split(r"[,，、；;]", str(cite or "")) if c.strip()]


def unanswered_facts(llm_item: dict, facts: Mapping[int, str], card: Optional[DisputeCard],
                     verify: CiteVerifier, retrieved: Sequence[str]) -> list[str]:
    """上一輪的疑點中，這一輪沒有合格回應的。

    合格：這一輪對同一項事實的回答全部是「符合」，且附的條號存在、出現在這一輪取回的片段中。
    改成「無關」、沒有條號、條號不存在或沒有取回，都不合格。
    只確認條號有取回，不能保證條文內容真的支持「符合」。
    """
    def key(fact: str) -> object:
        n = _fact_no({"fact": fact}, facts)
        return n if n in facts else "".join(unicodedata.normalize("NFKC", fact).split())

    def settled(c: dict) -> bool:
        cites = verify.valid(_split_cites(c.get("cite")))
        return _result(c) == "符合" and any(covers(cites, canon_cite(r)) for r in retrieved)

    out = []
    for fact in card.open_facts if card else []:
        answers = [c for c in listed_facts(llm_item) if key(str(c.get("fact") or "")) == key(fact)]
        if not answers or not all(settled(c) for c in answers):
            out.append(fact)
    return out


def merge_refill(first: dict, second: dict, facts: Mapping[int, str]) -> dict:
    """採用補填後的判定；補填時沒有重答的編號，保留第一次的回答（模型可能只回答漏掉的那幾條）。

    會補填代表第一次沒有「不符」或「待確認」，所以保留的只會是「符合」「無關」。
    """
    redone = {_fact_no(c, facts) for c in listed_facts(second)}
    kept = [c for c in listed_facts(first) if _fact_no(c, facts) not in redone | {None}]
    return {**second, "fact_checks": kept + listed_facts(second)}


def needs_refill(f: ItemFinding, llm_item: dict, facts: Mapping[int, str]) -> bool:
    """條文判讀題判 PASS，卻漏答事實編號或沒有核對任何事實：是漏填，不是真的不同意，先請模型補填。

    已經指出不符或待確認時不補問：那是真的有問題，重問可能把它蓋掉。
    """
    if f.item_type != ItemType.RULE_TEXT or str(llm_item.get("verdict", "")).upper() != Verdict.PASS.value:
        return False
    results = [_result(c) for c in listed_facts(llm_item)]
    if any(r not in ("符合", "無關") for r in results):
        return False
    return "符合" not in results or bool(missing_facts(llm_item, facts))


def unresolved_facts(f: ItemFinding, llm_item: dict, facts: Mapping[int, str]) -> list[tuple[str, str]]:
    """條文判讀題中，沒有確認符合的事實：[(說明, 條號)]。其他題型不檢查。

    「符合」「無關」以外的寫法（「不符合」「需待確認」等）一律視為未確認；漏答的編號也算。
    至少要有一項「符合」：全部無關或沒有列出任何事實，代表沒有核對。
    """
    if f.item_type != ItemType.RULE_TEXT:
        return []
    checks = listed_facts(llm_item)
    if not checks:
        return [("未列出事實對照（補填後仍缺）", "")]
    out = [(f"{c.get('fact') or '未載明'}（{c.get('result') or '未填結果'}）", str(c.get("cite") or ""))
           for c in checks if _result(c) not in ("符合", "無關")]
    out += [(f"{text}（未核對）", "") for text in missing_facts(llm_item, facts)]
    if not out and not any(_result(c) == "符合" for c in checks):
        out.append(("沒有任何一項事實對照為符合", ""))
    return out


def build_review(f: ItemFinding, verify: CiteVerifier, llm_item: Optional[dict] = None,
                 llm_note: str = "", hits: Sequence[SearchHit] = (),
                 card: Optional[DisputeCard] = None, facts: Mapping[int, str] = {},
                 retrieved: Sequence[str] = ()) -> Review:
    """把程式查核結果（與 LLM 判定，若有）合併成一筆 Review。

    合併規則（程式為主）：
    - 門檻題有 rule_check 結果 → verdict 以規則程式為準。
    - 系級與上位規定衝突 → verdict 一律 DISPUTED，兩邊條號都列。
    - 其餘採 LLM 判定；沒有 LLM 時用程式判定。
    - 條號一律再過 citation_verify，不存在或已修正的刪除。
    - error_type：程式查到的錯誤優先，其次才是 LLM 給的。
    - 第二輪（有爭點卡）沒有 LLM 判定 → 沿用上一輪查核判定且 agrees=False；爭點沒有重查，
      不可改用程式判定（那會沿用執行代理的判定，變成假的收斂）。
    - 第二輪判 PASS，但上一輪的疑點沒有合格回應 → 不採 PASS。retrieved 是這一輪取回的全部條號。
    - 沒有取得支持判定的獨立證據 → feedback 加註，不改判定（DISPUTED 本來就轉人工，不加註）。
    """
    p_verdict, p_cites = program_verdict(f, verify)
    exec_cites = [canon_cite(c) for c in (f.claim.cites if f.claim else [])]

    llm_verdict, llm_err, llm_agrees, llm_cites, llm_added, llm_fb = None, None, None, [], [], ""
    if llm_item:
        try:
            llm_verdict = Verdict(str(llm_item.get("verdict", "")).upper())
        except ValueError:
            llm_verdict = None
        try:
            llm_err = ErrorType(str(llm_item.get("error_type", "NONE")).upper())
        except ValueError:
            llm_err = None
        a = llm_item.get("agrees")
        llm_agrees = a if isinstance(a, bool) else None
        llm_cites = verify.valid([str(c) for c in llm_item.get("cites") or []])
        llm_added = verify.valid([str(c) for c in llm_item.get("added_cites") or []])
        llm_fb = str(llm_item.get("feedback") or "")
        unresolved_now = unresolved_facts(f, llm_item, facts)
        unanswered = unanswered_facts(llm_item, facts, card, verify, retrieved)
        if llm_verdict == Verdict.PASS and (unresolved_now or unanswered):
            # 有事實未確認符合、或根本沒有核對事實，卻判 PASS：不採 PASS。
            llm_verdict, llm_err, llm_agrees = Verdict.INSUFFICIENT, ErrorType.FACT_MISREAD, False
            llm_cites = verify.valid([c for _, cite in unresolved_now for c in _split_cites(cite)]) or llm_cites
            llm_fb = "；".join(part for part in (
                "事實對照未全數符合：" + "；".join(text for text, _ in unresolved_now) if unresolved_now else "",
                "上一輪的疑點未附這一輪取回的條號回應：" + "；".join(unanswered) if unanswered else "") if part)

    # 第二輪沒有 LLM 判定：爭點未重查，保留上一輪的判定與條號
    unresolved = (card is not None and llm_verdict is None
                  and f.rule_verdict is None and not f.force_disputed)
    if unresolved:
        p_verdict, p_cites = card.check_verdict, verify.valid(card.check_cites)

    # 判定
    if f.rule_verdict is not None or f.force_disputed or llm_verdict is None:
        verdict = p_verdict
    else:
        verdict = llm_verdict

    # 條號：程式必列的 ＋ LLM 的；都沒有就用程式判定的條號
    must = required_added(f, verify)
    cites = list(dict.fromkeys((p_cites if verdict == p_verdict else []) + llm_cites + must))
    if not cites:
        cites = p_cites
    added = [c for c in dict.fromkeys(must + llm_added + [c for c in cites])
             if not covers(exec_cites, c)]

    # 是否同意
    agrees = (not unresolved and f.claim is not None and verdict == f.claim.verdict and not f.errors
              and llm_agrees is not False and llm_err in (None, ErrorType.NONE))

    # 錯誤類型
    if agrees:
        err = ErrorType.NONE
    elif f.errors:
        err = f.top_error
    elif llm_err is not None:
        err = llm_err
    else:
        err = ErrorType.NONE

    gap = evidence_gap(f, llm_verdict, llm_cites, hits)
    gap_note = f"未取得支持判定的獨立證據（{gap}）" if gap and verdict != Verdict.DISPUTED else ""
    keep_note = "爭點未能重新查核，沿用上一輪查核判定" if unresolved else ""
    fb_parts = [*f.notes, llm_fb, llm_note, keep_note, gap_note]
    feedback = scrub("；".join(p for p in fb_parts if p)) or ("同意執行代理的判定" if agrees else "")
    return Review(item_id=f.item_id, agrees=agrees, verdict=verdict, cites=cites,
                  error_type=err, feedback=feedback, added_cites=added,
                  open_facts=open_facts(f, llm_item, facts) if llm_item else [],
                  judged=llm_verdict is not None)


def _label_queries(view: CheckView, queries: dict[str, list[str]], findings: dict[str, ItemFinding],
                   cards: dict[str, DisputeCard]) -> list[CheckQuery]:
    """依執行順序標出每筆查詢的要件與來源，供執行紀錄使用，不影響查核。

    與程式備援文字相同的一律標 program；模型碰巧寫出相同文字時也標 program，寧可少算不多算。
    """
    labelled = []
    for item_id, texts in queries.items():
        diff = cards[item_id].diff_type.value if item_id in cards else None
        backup = fallback_queries(view.case, item_id, diff, findings[item_id].desc)
        labelled += [CheckQuery(item_id=item_id, query=text, source="program" if text in backup else "llm")
                     for text in texts]
    return labelled


def run_checker(view: CheckView, tools: dict) -> CheckOutput:
    """查核代理主程式：輸入 CheckView 與工具字典，輸出 CheckOutput。

    tools：
      citation_verify(cite)          必要
      regs_search_full(query, k=5)   獨立檢索用（沒有就不做檢索）
      rule_check(case, item_id)      可選；消融實驗時可能不在 tools 裡
    """
    verify = CiteVerifier(tools["citation_verify"])
    rule_check = tools.get("rule_check")
    claims: dict[str, ClaimSummary] = {c.item_id: c for c in view.exec_claims}

    # 第一層：完整性一律對「全部要件」計算（第二輪也一樣，成本只有程式）
    all_ids = list(dict.fromkeys([it.item_id for it in view.case.items] + list(claims)))
    findings = {i: check_item(view.case, i, claims.get(i), view.conflicts, verify, rule_check)
                for i in all_ids}
    layer1_bad = any(not f.layer1_ok for f in findings.values())

    targets = _targets(view)
    for i in targets:
        if i not in findings:
            findings[i] = check_item(view.case, i, claims.get(i), view.conflicts, verify, rule_check)

    cards = {d.item_id: d for d in view.dispute_cards} if view.round >= 2 else {}

    # 第二層 c：獨立檢索（LLM 產查詢；LLM 不可用時改用程式查詢，檢索照做）
    llm_ok, notes, llm_err = True, [], ""
    try:
        queries, qnote = make_queries(view, targets, findings, cards, use_llm=True)
    except LLMDown as e:
        llm_ok, llm_err = False, str(e)
        queries, qnote = make_queries(view, targets, findings, cards, use_llm=False)
    if qnote:
        notes.append(qnote)
    search = run_search(tools.get("regs_search_full"), queries)
    sent = [] if search.tool_missing else _label_queries(view, queries, findings, cards)
    snippet_ids = list(dict.fromkeys(h.chunk_id for i in targets for h in search.hits.get(i, [])))

    # 第二層 d：判定（LLM 不可用或輸出無法解析 → 程式判定）
    judged: Optional[dict] = None
    if llm_ok:
        try:
            judged = judge(view, targets, findings, cards, search, verify)
        except LLMDown as e:
            llm_ok, llm_err = False, str(e)
    if not llm_ok:
        # 保留錯誤原因（例如 429 限流、503 忙線），方便判斷是暫時性還是設定問題
        reason = " ".join(llm_err.split())[:120]
        notes.append(f"未執行 LLM 查核（僅程式查核；LLM 錯誤：{reason}）" if reason
                     else "未執行 LLM 查核（僅程式查核）")
    elif judged is None:
        notes.append("LLM 判定輸出無法解析（僅程式查核）")
        judged = {}

    # 漏答事實編號：只補問一次。補填失敗或仍漏答時，由 build_review 擋下 PASS
    facts = numbered_facts(view.case)
    missing = [i for i in targets if judged and i in judged and needs_refill(findings[i], judged[i], facts)]
    if missing:
        try:
            refilled = judge(view, missing, findings, cards, search, verify, refill=True) or {}
        except LLMDown:
            refilled = {}
        judged.update({i: merge_refill(judged[i], r, facts) for i, r in refilled.items() if listed_facts(r)})

    retrieved = list(dict.fromkeys(h.cite for i in targets for h in search.hits.get(i, []) if h.cite))
    reviews = []
    for i in targets:
        item = judged.get(i) if judged else None
        llm_note = "" if item is not None else ("；".join(notes) or "LLM 未對此要件輸出判定（僅程式查核）")
        # 檢索工具故障一律加註（不論 LLM 是否有判定），避免裁決把故障當成「沒有證據」
        note = "；".join(n for n in (search.note(i), llm_note) if n)
        reviews.append(build_review(findings[i], verify, item, note, search.hits.get(i, []),
                                    cards.get(i), facts, retrieved))
    return CheckOutput(reviews=reviews, completeness_ok=not layer1_bad, snippet_ids=snippet_ids,
                       search_ok=search.ok, queries=sent)
