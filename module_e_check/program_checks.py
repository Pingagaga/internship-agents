"""E：查核代理的程式查核部分（不呼叫 LLM）。

包含：
  第一層　完整性（每個要件都有 Claim、每個 Claim 有條號、衝突清單有處理）
  第二層 a 條號查核（citation_verify：不存在／已修正／衝突要件只引系級）
  第二層 b 數值查核（THRESHOLD 題用 rule_check 重算）
以及「沒有 LLM 時」的程式判定，與條號正規化、禁用字詞處理等共用小工具。

注意：這裡的工具一律由 run_checker 從 tools 參數傳入，不 import 其他模組。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from common.contracts import (Case, CitationCheck, ClaimSummary, Conflict, DocStatus, ErrorType,
                              ItemType, Level, LEVEL_RANK, RuleCheckResult, Verdict, ITEM_CATALOG)
from common.textnorm import canon_article, cite_matches, parse_cite

# 一個要件同時有多種錯誤時，error_type 取最前面的；其餘寫進 feedback。
ERROR_PRIORITY = [ErrorType.WRONG_ARTICLE, ErrorType.WRONG_VALUE,
                  ErrorType.OUTDATED_ARTICLE, ErrorType.INCOMPLETE]

# 小組規則：任何輸出都不得寫「某規定無效／已失效」。
_FORBIDDEN = re.compile(r"已失效|失效|無效")
# canon_article 的輸出格式，例："第6-1條第1項第3款"、"第4點"
_CANON_FORM = re.compile(r"(?:第\d+(?:-\d+)?[條點項款目])+")


def canon_cite(cite: str) -> str:
    """把 cite 的條號部分正規化（'X:第 九 點第一款' → 'X:第9點第1款'）。

    條號不是「第X條／點」格式（例：Q12、p1）時保持原樣，只去掉前後空白。
    """
    doc_id, art = parse_cite((cite or "").strip())
    art = art.strip()
    # 已經是正規寫法就不再轉：common.textnorm.canon_article 對 "第6-1條…" 不是冪等
    # （會變成 "第1項…"），已提介面修改提案；修好前先在這裡擋。
    if _CANON_FORM.fullmatch(art):
        return f"{doc_id.strip()}:{art}"
    ca = canon_article(art)
    return f"{doc_id.strip()}:{ca or art}"


def scrub(text: str) -> str:
    """移除「無效／失效」等不允許的字眼，改寫成「效力待人工確認」。"""
    return _FORBIDDEN.sub("效力待人工確認", text or "")


def covers(cites: list[str], target: str) -> bool:
    """cites 裡是否有任一條指到 target（上下層條號都算，用 cite_matches）。"""
    return any(cite_matches(c, target) or cite_matches(target, c) for c in cites)


class CiteVerifier:
    """包裝 tools["citation_verify"]，同一個 cite 只查一次。工具出錯時視為不存在。"""

    def __init__(self, fn: Callable[[str], CitationCheck]):
        self._fn = fn
        self._cache: dict[str, CitationCheck] = {}

    def __call__(self, cite: str) -> CitationCheck:
        """回傳 cite 的查核結果（有快取）。"""
        c = canon_cite(cite)
        if c not in self._cache:
            try:
                self._cache[c] = self._fn(c)
            except Exception:
                self._cache[c] = CitationCheck(cite=c, exists=False)
        return self._cache[c]

    def valid(self, cites: list[str]) -> list[str]:
        """只留下存在、且不是已修正（amended）的條號；去重、保持順序。"""
        out: list[str] = []
        for c in cites:
            chk = self(c)
            cc = canon_cite(c)
            if chk.exists and chk.status != DocStatus.AMENDED and cc not in out:
                out.append(cc)
        return out


@dataclass
class ItemFinding:
    """單一要件的程式查核結果（第一層＋第二層 a、b）。"""
    item_id: str
    item_type: ItemType
    claim: Optional[ClaimSummary]
    errors: list[ErrorType] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)       # 中文說明，進 feedback
    valid_cites: list[str] = field(default_factory=list)  # 執行代理條號中存在且非 amended 的
    rule: Optional[RuleCheckResult] = None                # 本輪自己呼叫 rule_check 的結果
    rule_verdict: Optional[Verdict] = None                 # rule_check 算出的 PASS／FAIL
    desc: str = ""                                         # 給查詢與判定提示的要件說明（見 item_desc）
    conflicts: list[Conflict] = field(default_factory=list)
    conflict_missing: list[str] = field(default_factory=list)  # 衝突條號中執行代理沒引用的
    force_disputed: bool = False                           # 系級與上位衝突 → 必須 DISPUTED
    layer1_ok: bool = True                                 # 第一層完整性是否通過

    def add(self, err: ErrorType, note: str) -> None:
        """記一筆錯誤（同類型不重複記錯誤，但說明照記）。"""
        if err not in self.errors:
            self.errors.append(err)
        if note not in self.notes:
            self.notes.append(note)

    @property
    def top_error(self) -> ErrorType:
        """依 ERROR_PRIORITY 取最嚴重的錯誤類型；沒有錯誤回 NONE。"""
        for e in ERROR_PRIORITY:
            if e in self.errors:
                return e
        return ErrorType.NONE


def item_type_of(case: Case, item_id: str) -> ItemType:
    """要件類型：先看案件 items，再看 ITEM_CATALOG；都沒有當 RULE_TEXT。"""
    for it in case.items:
        if it.item_id == item_id:
            return it.type
    meta = ITEM_CATALOG.get(item_id)
    return meta["type"] if meta else ItemType.RULE_TEXT


def item_desc(case: Case, item_id: str, prefer_question: bool = False) -> str:
    """要件說明。

    一般模式：ITEM_CATALOG 的 desc，沒有就用案件 items 的 question。
    prefer_question=True（無規則消融：沒有 rule_check）：優先用 F 給的中性 CaseItem.question，
    避免 ITEM_CATALOG 中「至多 80 小時」這類固定門檻答案帶進查詢與判定提示；question 為空才退回 desc。
    """
    question = next((it.question for it in case.items if it.item_id == item_id and it.question.strip()), "")
    if prefer_question and question:
        return question
    meta = ITEM_CATALOG.get(item_id)
    if meta:
        return meta["desc"]
    return question or item_id


def is_dept_vs_upper(conflict: Conflict, verify: CiteVerifier) -> bool:
    """衝突的兩邊是否為「系級 vs 上位規定」（層級由 citation_verify 回報，不用猜）。"""
    levels = [verify(c).level for c in conflict.cites]
    levels = [l for l in levels if l is not None]
    return Level.DEPT in levels and any(LEVEL_RANK[l] > LEVEL_RANK[Level.DEPT] for l in levels)


def check_item(case: Case, item_id: str, claim: Optional[ClaimSummary], conflicts: list[Conflict],
               verify: CiteVerifier, rule_check: Optional[Callable]) -> ItemFinding:
    """對一個要件跑第一層與第二層 a、b 的程式查核。

    rule_check 為 None（消融實驗拿掉工具）時跳過數值查核，不改用 view.rule_results。
    """
    f = ItemFinding(item_id=item_id, item_type=item_type_of(case, item_id), claim=claim,
                    conflicts=[c for c in conflicts if item_id in c.item_ids],
                    desc=item_desc(case, item_id, prefer_question=rule_check is None))
    cites = [canon_cite(c) for c in (claim.cites if claim else [])]

    # ── 第一層：完整性 ──
    if claim is None:
        f.add(ErrorType.INCOMPLETE, "執行代理未對此要件提出判定")
        f.layer1_ok = False
    elif not cites:
        f.add(ErrorType.INCOMPLETE, "執行代理的判定未附條號")
        f.layer1_ok = False

    for cf in f.conflicts:
        missing = [c for c in cf.cites if not covers(cites, canon_cite(c))]
        f.conflict_missing += [canon_cite(c) for c in missing if canon_cite(c) not in f.conflict_missing]
        handled = (claim is not None and claim.verdict == Verdict.DISPUTED) or not missing
        if not handled:
            f.layer1_ok = False
            f.add(ErrorType.INCOMPLETE,
                  f"衝突 {cf.conflict_id}（{cf.topic}）未處理：未判 DISPUTED，且未引用 {'、'.join(missing)}")
        if is_dept_vs_upper(cf, verify):
            f.force_disputed = True

    # ── 第二層 a：條號查核 ──
    for c in cites:
        chk = verify(c)
        if not chk.exists:
            f.add(ErrorType.WRONG_ARTICLE, f"條號 {c} 在規章庫中不存在")
        elif chk.status == DocStatus.AMENDED:
            f.add(ErrorType.OUTDATED_ARTICLE, f"條號 {c} 所屬文件已修正，應改引現行版本")
    f.valid_cites = verify.valid(cites)
    if f.conflicts and f.valid_cites and all(verify(c).level == Level.DEPT for c in f.valid_cites):
        f.add(ErrorType.INCOMPLETE, "此要件在衝突清單上，卻只引用系級條文，未列出上位規定條號")

    # ── 第二層 b：數值查核（只有 THRESHOLD 題、且 tools 有 rule_check）──
    if f.item_type == ItemType.THRESHOLD and rule_check is not None:
        try:
            r = rule_check(case, item_id)
        except Exception:
            r = None
        if r is not None:
            f.rule = r
            if r.applicable and r.passed is not None:
                f.rule_verdict = Verdict.PASS if r.passed else Verdict.FAIL
                if claim is not None and claim.verdict != f.rule_verdict:
                    f.add(ErrorType.WRONG_VALUE,
                          f"規則程式重算為 {f.rule_verdict.value}（{r.formula}），與執行代理的 {claim.verdict.value} 不同")
    return f


def program_verdict(f: ItemFinding, verify: CiteVerifier) -> tuple[Verdict, list[str]]:
    """只靠程式查核結果決定查核代理自己的判定與條號（沒有 LLM 或 LLM 失敗時用）。

    優先順序：門檻題以 rule_check 為準 → 系級與上位衝突判 DISPUTED → 沿用執行代理判定；
    沒有判定或沒有有效條號 → INSUFFICIENT。
    """
    if f.rule_verdict is not None:
        return f.rule_verdict, verify.valid(f.rule.cites) or f.valid_cites
    if f.force_disputed:
        cf_cites = [c for cf in f.conflicts for c in cf.cites]
        return Verdict.DISPUTED, verify.valid(f.valid_cites + cf_cites)
    if f.claim is None or not f.valid_cites:
        return Verdict.INSUFFICIENT, []
    return f.claim.verdict, f.valid_cites


def required_added(f: ItemFinding, verify: CiteVerifier) -> list[str]:
    """程式認定一定要補上的條號：衝突另一邊的條號、門檻題規則程式的條號。"""
    out = list(f.conflict_missing)
    if f.rule_verdict is not None and f.rule is not None:
        out += f.rule.cites
    return verify.valid(out)
