"""E：查核代理的 LLM 步驟（第二層 c 獨立檢索、d 判定）。

成本控制：每一輪通常 2 次 LLM 呼叫（產生查詢 1 次、判定 1 次）；
條文判讀題判 PASS 卻漏答事實編號時，補填 1 次，最多 3 次。
這裡直接用 common.llm.llm(json_mode=True) 並自己解析，不用 llm_json：
llm_json 解析失敗會自動再呼叫一次，呼叫次數就無法控制。解析失敗時改用程式結果，不重試。
檢索次數由程式寫死：每個要件 2 個查詢 × k=5。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from common.contracts import Case, CheckView, DisputeCard, ItemType, SearchHit
from common.llm import Budget, llm

from .program_checks import CiteVerifier, ItemFinding, canon_cite, item_desc
from .prompts import FALLBACK_QUERY_SUFFIX, JUDGE_PROMPT, QUERY_PROMPT, REFILL_HINT, ROUND2_HINTS

QUERIES_PER_ITEM = 2
SEARCH_K = 5


class LLMDown(Exception):
    """LLM 無法呼叫（沒有金鑰、網路或 API 錯誤）。"""


def call_json(prompt: str, kind: str, max_new_tokens: int) -> Optional[dict]:
    """呼叫一次 LLM 並解析 JSON。

    無法呼叫 → 丟 LLMDown；輸出不是合法 JSON → 回 None（不重試）。
    呼叫次數上限（Budget）照樣往外丟，不吞掉。
    """
    try:
        raw = llm(prompt, kind=kind, max_new_tokens=max_new_tokens, json_mode=True)
    except Budget:
        raise
    except Exception as e:
        raise LLMDown(f"{type(e).__name__}：{e}") from e
    m = re.search(r"[\[{].*[\]}]", raw or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else {"reviews": data} if isinstance(data, list) else None


# ───────── 組 prompt 用的文字區塊 ─────────

def case_summary(case: Case) -> str:
    """把案件欄位整理成條列文字（申請原文放在 <案件申請文字> 標籤內，視為資料）。"""
    s, i = case.student, case.internship
    lines = [
        f"- 學生：{s.dept}／{s.program}／{s.grade if s.grade is not None else '未載明'}年級／"
        f"{'境外生' if s.is_foreign else '非境外生'}",
        f"- 實習：{'國內' if i.course_type == 'domestic' else '海外'}；"
        f"{i.academic_year or '未載明'}學年度{i.semester or ''}學期；"
        f"學分 {i.credits if i.credits is not None else '未載明'}；總時數 {i.hours if i.hours is not None else '未載明'}；"
        f"週數 {i.weeks if i.weeks is not None else '未載明'}；每週天數 {i.days_per_week if i.days_per_week is not None else '未載明'}；"
        f"每日時數 {i.hours_per_day if i.hours_per_day is not None else '未載明'}；每週時數 {i.hours_per_week if i.hours_per_week is not None else '未載明'}",
        f"- 機構：{i.org_name or '未載明'}；契約類型：{i.employment}；職務：{i.job_description or '未載明'}",
        f"- 已附文件：{'、'.join(case.attachments) or '無'}",
        "- 事實：" + ("；".join(i.facts) if i.facts else "無"),
    ]
    if case.raw_text:
        lines.append(f"<案件申請文字>{case.raw_text}</案件申請文字>")
    return "\n".join(lines)


def numbered_facts(case: Case) -> dict[int, str]:
    """案件事實依序編號（F1、F2…）；checker 用同一份編號檢查模型有沒有漏答。"""
    return dict(enumerate((" ".join(t.split()) for t in case.internship.facts if t.strip()), start=1))


def _facts_block(case: Case) -> str:
    return ("\n".join(f"F{n}. {t}" for n, t in numbered_facts(case).items())
            or "（前處理沒有擷取到事實；請依申請文字自行逐條列出並編號）")


def _round_hint(view: CheckView) -> str:
    if view.round >= 2:
        return "\n※ 這是第二輪查核：只重查有爭點的要件，請依各要件的「爭點類型」調整方向。\n"
    return ""


def _card_line(card: Optional[DisputeCard]) -> str:
    if card is None:
        return ""
    return (f"\n  爭點類型：{card.diff_type.value}（{ROUND2_HINTS[card.diff_type.value]}）"
            f"\n  上一輪查核判定：{card.check_verdict.value}｜條號：{'、'.join(card.check_cites) or '無'}"
            + (f"\n  上一輪你認為不符或待確認的事實：{'；'.join(card.open_facts)}"
               "（必須先回應，不可改成「無關」；要改成「符合」，須附這一輪片段中的條號）" if card.open_facts else ""))


def _claim_line(f: ItemFinding, case: Case) -> str:
    c = f.claim
    head = f"- {f.item_id}（{f.item_type.value}）：{f.desc or item_desc(case, f.item_id)}"
    if c is None:
        return head + "｜執行代理判定：無"
    return head + f"｜執行代理判定：{c.verdict.value}｜條號：{'、'.join(c.cites) or '無'}"


# ───────── 第二層 c：獨立檢索 ─────────

def fallback_queries(case: Case, item_id: str, diff: Optional[str], desc: str = "") -> list[str]:
    """程式產生的查詢（LLM 不可用或沒給查詢時補上）。desc 為 ItemFinding.desc（無規則消融時是中性說明）。"""
    d = desc or item_desc(case, item_id)
    return [d, f"{d} {FALLBACK_QUERY_SUFFIX.get(diff, FALLBACK_QUERY_SUFFIX[None])}"]


def make_queries(view: CheckView, targets: list[str], findings: dict[str, ItemFinding],
                 cards: dict[str, DisputeCard], use_llm: bool) -> tuple[dict[str, list[str]], str]:
    """每個要件產生剛好 2 個查詢。回傳 (查詢表, 說明)；LLM 不可用時丟 LLMDown。"""
    llm_q: dict = {}
    note = ""
    if use_llm:
        prompt = QUERY_PROMPT.format(
            round_hint=_round_hint(view), case_summary=case_summary(view.case),
            items_block="\n".join(_claim_line(findings[i], view.case) + _card_line(cards.get(i))
                                  for i in targets),
            item_ids="、".join(targets))
        data = call_json(prompt, kind="查核-查詢", max_new_tokens=1024)
        if data is None:
            note = "LLM 查詢輸出無法解析，改用程式查詢"
        else:
            llm_q = data.get("queries") if isinstance(data.get("queries"), dict) else {}
    out: dict[str, list[str]] = {}
    for i in targets:
        diff = cards[i].diff_type.value if i in cards else None
        qs = [str(q).strip() for q in (llm_q.get(i) or []) if str(q).strip()][:QUERIES_PER_ITEM]
        for q in fallback_queries(view.case, i, diff, findings[i].desc if i in findings else ""):
            if len(qs) >= QUERIES_PER_ITEM:
                break
            if q not in qs:
                qs.append(q)
        out[i] = qs
    return out, note


@dataclass
class SearchResult:
    """獨立檢索的結果。

    hits：每個要件的片段（依 chunk_id 去重）。
    failed：每個要件失敗的查詢數與例外類型，例如 {"R_INSURANCE": (2, 2, "RuntimeError")}
            代表 2 個查詢中 2 個失敗。沒有失敗的要件不會出現。
    tool_missing：tools 裡沒有 regs_search_full（例如消融實驗），完全沒做檢索。
    「真的沒找到」＝不在 failed、tool_missing 為 False、hits 為空。
    """
    hits: dict[str, list[SearchHit]] = field(default_factory=dict)
    failed: dict[str, tuple[int, int, str]] = field(default_factory=dict)
    tool_missing: bool = False
    attempted: int = 0                     # 實際呼叫檢索工具的次數

    @property
    def ok(self) -> Optional[bool]:
        """給 CheckOutput.search_ok：True 正常（含沒找到）／False 任一次失敗／None 未執行檢索。"""
        if self.tool_missing or self.attempted == 0:
            return None
        return not self.failed

    def note(self, item_id: str) -> str:
        """給 feedback 的一句說明；檢索正常（含真的沒找到）時回空字串。"""
        if self.tool_missing:
            return "未提供檢索工具，未做獨立檢索"
        if item_id not in self.failed:
            return ""
        n_fail, n_total, err = self.failed[item_id]
        if n_fail >= n_total:
            return f"獨立檢索失敗（工具錯誤：{err}），本要件未經獨立檢索查證"
        return f"獨立檢索部分失敗（{n_fail}/{n_total} 個查詢工具錯誤：{err}）"

    def prompt_line(self, item_id: str) -> str:
        """判定 prompt 中沒有片段或部分失敗時的說明；不可把工具故障寫成「沒有檢索到片段」。"""
        if self.tool_missing:
            return "（未提供檢索工具，沒有片段；不可據此認定規章沒有相關規定）"
        if item_id in self.failed:
            n_fail, n_total, _ = self.failed[item_id]
            if n_fail >= n_total:
                return "（檢索工具執行失敗，片段不可用；不可據此認定規章沒有相關規定）"
            if not self.hits.get(item_id):
                return f"（{n_fail}/{n_total} 個查詢因檢索工具執行失敗而沒有結果，其餘查詢沒有檢索到片段）"
            return f"（另有 {n_fail}/{n_total} 個查詢因檢索工具執行失敗而沒有結果）"
        return "" if self.hits.get(item_id) else "（沒有檢索到片段）"


def run_search(search: Optional[Callable], queries: dict[str, list[str]]) -> SearchResult:
    """依查詢表執行 regs_search_full（每個查詢 k=5），每個要件的結果依 chunk_id 去重。

    工具拋出例外時不中斷查核，但記錄在 SearchResult.failed，與「真的沒找到」分開。
    """
    if search is None:
        return SearchResult(hits={i: [] for i in queries}, tool_missing=True)
    res = SearchResult()
    for item_id, qs in queries.items():
        seen, hits, n_fail, err = set(), [], 0, ""
        for q in qs:
            res.attempted += 1
            try:
                got = search(q, k=SEARCH_K)
            except Exception as e:
                n_fail += 1
                err = err or type(e).__name__
                continue
            for h in got:
                if h.chunk_id not in seen:
                    seen.add(h.chunk_id)
                    hits.append(h)
        res.hits[item_id] = hits
        if n_fail:
            res.failed[item_id] = (n_fail, len(qs), err)
    return res


# ───────── 第二層 d：判定 ─────────

def judge(view: CheckView, targets: list[str], findings: dict[str, ItemFinding],
          cards: dict[str, DisputeCard], search: SearchResult,
          verify: CiteVerifier, refill: bool = False) -> Optional[dict[str, dict]]:
    """LLM 判定一次，回傳 {item_id: 該要件的原始輸出 dict}；輸出無法解析回 None。

    片段給全文：關鍵句可能在條文後段，截斷會讓模型看不到。
    refill：targets 是漏填事實對照的要件，只重問這些；片段仍給本輪全部要件的（可跨要件使用）。
    """
    # 條號查核區塊：執行代理條號、規則程式條號、衝突條號、爭點卡條號
    cites: list[str] = []
    for i in targets:
        f = findings[i]
        cites += (f.claim.cites if f.claim else [])
        cites += (f.rule.cites if f.rule else [])
        cites += [c for cf in f.conflicts for c in cf.cites]
        if i in cards:
            cites += cards[i].exec_cites + cards[i].check_cites
    cite_lines = []
    for c in dict.fromkeys(canon_cite(x) for x in cites):
        chk = verify(c)
        if chk.exists:
            cite_lines.append(f"- {c}｜存在｜層級 {chk.level.value if chk.level else '?'}｜"
                              f"效力 {chk.status.value if chk.status else '?'}｜<條文摘錄>{chk.excerpt}</條文摘錄>")
        else:
            cite_lines.append(f"- {c}｜不存在")

    prog_lines = []
    for i in targets:
        f = findings[i]
        parts = list(f.notes) or ["條號與完整性查核未發現問題"]
        if f.rule is not None and f.rule.formula:
            parts.append(f"規則程式計算：{f.rule.formula}（{f.rule_verdict.value if f.rule_verdict else '無法判定'}）")
        if f.item_type == ItemType.THRESHOLD and f.rule_verdict is None:
            # 消融實驗拿掉 rule_check 時，不可讓模型以為數值已被程式核對過
            parts.append("未執行數值查核（規則程式不可用或無法判定）：請從片段找出門檻數值，"
                         "與案件數值實際計算後再判定，不可因上述查核未發現問題就同意")
        if f.force_disputed:
            parts.append("此要件在衝突清單上，且為系級與上位規定衝突")
        prog_lines.append(f"- {i}：" + "；".join(parts))

    snip_lines = []
    for i in (search.hits if refill else targets):
        snip_lines.append(f"〔{i}〕")
        for h in search.hits.get(i, []):
            snip_lines.append(f"<片段 cite=\"{h.cite}\" 層級=\"{h.level.value}\" 效力=\"{h.status.value}\" "
                              f"文件=\"{h.doc_name}\">{h.text}</片段>")
        line = search.prompt_line(i)
        if line:
            snip_lines.append(line)

    prompt = JUDGE_PROMPT.format(
        round_hint=_round_hint(view) + (REFILL_HINT if refill else ""), case_summary=case_summary(view.case),
        claims_block="\n".join(_claim_line(findings[i], view.case) + _card_line(cards.get(i)) for i in targets),
        cite_block="\n".join(cite_lines) or "（無）",
        program_block="\n".join(prog_lines),
        snippet_block="\n".join(snip_lines),
        facts_block=_facts_block(view.case),
        item_ids="、".join(targets))
    data = call_json(prompt, kind="查核-補填" if refill else "查核-判定", max_new_tokens=8192)
    if data is None:
        return None
    out: dict[str, dict] = {}
    for r in data.get("reviews") or []:
        if isinstance(r, dict) and r.get("item_id") in targets and r["item_id"] not in out:
            out[r["item_id"]] = r
    return out
