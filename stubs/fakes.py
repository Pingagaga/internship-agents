"""假模組：每個公開函式都有一份「格式正確、邏輯很陽春」的假實作。

用途：別人的模組還沒做好時，你可以先接這裡的假函式開發與測試。
規則：假函式的輸入輸出與真函式完全相同；真模組完成後，F 只要換 import 就能接上。
不要在這裡寫正式邏輯，也不要修改函式簽名。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from common.contracts import (Case, CheckOutput, CheckView, CitationCheck, Claim, Conflict,
                              Document, Chunk, ErrorType, ExecOutput, ExecView, FinalReport,
                              PrecedenceResult, ResolveResult, Review, RuleCheckResult,
                              ScopeResult, SearchHit, Verdict, ITEM_CATALOG, LEVEL_RANK, Level)
from common.textnorm import cite_matches, normalize

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures"


def _chunks() -> list[Chunk]:
    return [Chunk.model_validate(json.loads(l)) for l in open(FIX / "chunks_sample.jsonl", encoding="utf-8")]


def load_case(case_id: str) -> Case:
    return Case.model_validate(json.load(open(FIX / f"case_{case_id}.json", encoding="utf-8")))


# ───── A：規章庫與檢索 ─────
def load_documents() -> list[Document]:
    import csv
    rows = list(csv.DictReader(open(ROOT / "data/meta/documents.seed.csv", encoding="utf-8")))
    for r in rows:
        r["supersedes"] = [x for x in r["supersedes"].split(";") if x]
        r["duplicate_of"] = r["duplicate_of"] or None
    return [Document.model_validate(r) for r in rows]


def load_chunks() -> list[Chunk]:
    return _chunks()


def _keyword_search(query: str, pool: list[Chunk], k: int) -> list[SearchHit]:
    q = set(normalize(query))
    scored = sorted(pool, key=lambda c: -len(q & set(normalize(c.text))))
    return [SearchHit(**c.model_dump(), rank=i + 1, score=float(len(q & set(normalize(c.text)))) / max(len(q), 1))
            for i, c in enumerate(scored[:k])]


def regs_search(query: str, doc_ids: list[str], k: int = 5) -> list[SearchHit]:
    return _keyword_search(query, [c for c in _chunks() if c.doc_id in doc_ids], k)


def regs_search_full(query: str, k: int = 5) -> list[SearchHit]:
    return _keyword_search(query, _chunks(), k)


def get_chunks_by_cite(cite: str) -> list[Chunk]:
    return [c for c in _chunks() if cite_matches(cite, c.cite)]


# ───── B：規則與確定性工具 ─────
def rule_check(case: Case, item_id: str) -> RuleCheckResult:
    i = case.internship
    if item_id == "R_HOURS_PER_CREDIT":
        if i.credits is None or i.hours is None:
            return RuleCheckResult(item_id=item_id, applicable=True, missing_fields=["credits", "hours"])
        cap = 80 * i.credits
        return RuleCheckResult(item_id=item_id, applicable=True, passed=i.hours <= cap,
                               formula=f"{i.hours:g} {'≤' if i.hours <= cap else '>'} 80 × {i.credits:g} = {cap:g}",
                               cites=["SCH-IMPL-20260423:第4點"])
    if item_id == "R_HOURS_PER_TERM":
        if i.hours is None:
            return RuleCheckResult(item_id=item_id, applicable=True, missing_fields=["hours"])
        return RuleCheckResult(item_id=item_id, applicable=True, passed=i.hours <= 720,
                               formula=f"{i.hours:g} {'≤' if i.hours <= 720 else '>'} 720",
                               cites=["SCH-IMPL-20260423:第4點"])
    if item_id == "R_CONTRACT":
        ok = "CONTRACT" in case.attachments
        return RuleCheckResult(item_id=item_id, applicable=True, passed=ok if ok else None,
                               missing_docs=[] if ok else ["CONTRACT"], cites=["MOE-LAW-COOP-20250623:第6-1條第1項第3款"])
    return RuleCheckResult(item_id=item_id, applicable=False)


def rule_resolve(case: Case) -> ResolveResult:
    ids = [d.doc_id for d in load_documents()
           if not (case.internship.course_type == "domestic" and "OVERSEAS" in d.doc_id)]
    return ResolveResult(applicable_doc_ids=ids,
                         excluded=[{"doc_id": "MOE-GUIDE-OVERSEAS-20231228", "reason": "本案為國內實習"}])


def rule_conflict(case: Case, doc_ids: list[str]) -> list[Conflict]:
    if "R_INSURANCE" in [x.item_id for x in case.items]:
        return [Conflict(conflict_id="C1", topic="實習保險費用與責任", item_ids=["R_INSURANCE"],
                         cites=["DEPT-IMPL-20141008:第4條", "SCH-IMPL-20260423:第9點第1款"],
                         summary="系級寫保險由企業自訂；校級寫學系應投保團體傷害保險並負擔費用")]
    return []


def rule_precedence(cites: list[str]) -> PrecedenceResult:
    docs = {d.doc_id: d for d in load_documents()}
    levels = [docs[c.split(":")[0]].level for c in cites]
    if Level.DEPT in levels and any(LEVEL_RANK[l] > 1 for l in levels):
        return PrecedenceResult(cites=cites, basis="DEPT_FIRST", status="needs_human",
                                note="系級與上位規定寫法衝突，系統不自行選擇")
    top = max(cites, key=lambda c: LEVEL_RANK[docs[c.split(':')[0]].level])
    return PrecedenceResult(cites=cites, preferred=top, basis="HIGHER_LEVEL", status="resolved")


def citation_verify(cite: str) -> CitationCheck:
    hits = get_chunks_by_cite(cite)
    if not hits:
        return CitationCheck(cite=cite, exists=False)
    c = hits[0]
    return CitationCheck(cite=cite, exists=True, status=c.status, level=c.level, excerpt=c.text[:200])


# ───── C：前處理與輸出 ─────
def case_extract(raw_text: str, case_id: str | None = None) -> Case:
    for cid in ("S2", "N02", "D01", "M01"):
        c = load_case(cid)
        if normalize(c.raw_text) == normalize(raw_text):
            return c
    return load_case("S2").model_copy(update={"case_id": case_id or "UNKNOWN", "raw_text": raw_text})


def scope_check(case: Case, question: str = "") -> ScopeResult:
    bad = [w for w in ("錄取", "評價", "推薦哪家") if w in question]
    return ScopeResult(in_scope=not bad, out_of_scope_questions=[question] if bad else [],
                       reason="涉及預測或評價，不在審查範圍" if bad else "")


def report_render(report: FinalReport, case: Case) -> str:
    lines = [f"# 審查報告 {report.case_id}（初步判定：{report.overall.value}）"]
    for it in report.items:
        lines.append(f"- {it.item_id}：{it.verdict.value}（信心 {it.confidence.value}）{'、'.join(it.cites)}")
    lines.append("待補件：" + ("、".join(report.missing_docs) or "無"))
    return "\n".join(lines)


# ───── D：執行代理 ─────
def run_executor(view: ExecView, tools: dict) -> ExecOutput:
    claims = []
    rr = {r.item_id: r for r in view.rule_results}
    for it in view.case.items:
        r = rr.get(it.item_id)
        if r and r.applicable and r.passed is not None:
            v = Verdict.PASS if r.passed else Verdict.FAIL
            claims.append(Claim(item_id=it.item_id, verdict=v, cites=r.cites, reasoning=r.formula))
        else:
            hits = tools["regs_search"](it.question, k=3)
            claims.append(Claim(item_id=it.item_id, verdict=Verdict.PASS, cites=[h.cite for h in hits[:1]]))
    return ExecOutput(claims=claims, conflict_responses={c.conflict_id: "依系級條文" for c in view.conflicts})


# ───── E：查核代理 ─────
def run_checker(view: CheckView, tools: dict) -> CheckOutput:
    reviews = []
    for cl in view.exec_claims:
        checks = [tools["citation_verify"](c) for c in cl.cites]
        bad = [c for c in checks if not c.exists]
        reviews.append(Review(item_id=cl.item_id, agrees=not bad, verdict=cl.verdict, cites=cl.cites,
                              error_type=ErrorType.WRONG_ARTICLE if bad else ErrorType.NONE))
    return CheckOutput(reviews=reviews, completeness_ok=len(view.exec_claims) == len(view.case.items))
