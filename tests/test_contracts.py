"""介面合約測試。每個人 push 前跑自己那一段：
    pytest tests/test_contracts.py -k A      # A 跑
    pytest tests/test_contracts.py -k "B or isolation"
模組還沒實作（NotImplementedError）時測試會 skip，不算失敗。
加上 --fakes 會改測 stubs/fakes.py，確認測試本身沒問題：pytest tests/test_contracts.py --fakes
"""
from __future__ import annotations

import ast
import json
from functools import partial
from pathlib import Path

import pytest

from common.contracts import (Case, CheckOutput, CheckView, CitationCheck, ClaimSummary, Conflict,
                              Document, Chunk, ExecOutput, ExecView, FinalReport, PrecedenceResult,
                              ResolveResult, RuleCheckResult, ScopeResult, SearchHit, ITEM_CATALOG)
from stubs import fakes

ROOT = Path(__file__).resolve().parents[1]
CASES = ["S2", "N02", "D01", "M01"]


def _real(module: str, name: str):
    import importlib
    return getattr(importlib.import_module(module), name)


@pytest.fixture
def impl(request):
    """回傳要測的實作：預設測真模組，--fakes 時測假模組。"""
    use_fakes = request.config.getoption("--fakes")

    def get(module, name):
        return getattr(fakes, name) if use_fakes else _real(module, name)
    return get


def _call(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except NotImplementedError:
        pytest.skip(f"{fn.__module__}.{fn.__name__} 尚未實作")


# ───── A ─────
def test_A_documents(impl):
    docs = _call(impl("module_a_corpus.retriever", "load_documents"))
    assert docs and all(isinstance(d, Document) for d in docs)
    assert len({d.doc_id for d in docs}) == len(docs), "doc_id 不可重複"


def test_A_chunks_have_cite(impl):
    chunks = _call(impl("module_a_corpus.retriever", "load_chunks"))
    assert chunks and all(isinstance(c, Chunk) for c in chunks)
    for c in chunks:
        assert c.cite.startswith(c.doc_id + ":"), f"cite 格式錯：{c.cite}"


def test_A_search_respects_doc_ids(impl):
    hits = _call(impl("module_a_corpus.retriever", "regs_search"), "實習保險", ["SCH-IMPL-20250501"], k=3)
    assert all(isinstance(h, SearchHit) for h in hits)
    assert all(h.doc_id == "SCH-IMPL-20250501" for h in hits), "regs_search 不可回傳 doc_ids 以外的文件"


def test_A_search_full(impl):
    hits = _call(impl("module_a_corpus.retriever", "regs_search_full"), "每一學分實習時數", k=5)
    assert 0 < len(hits) <= 5 and [h.rank for h in hits] == list(range(1, len(hits) + 1))


# ───── B ─────
def test_B_rule_check_N02(impl):
    r = _call(impl("module_b_rules.tools", "rule_check"), fakes.load_case("N02"), "R_HOURS_PER_CREDIT")
    assert isinstance(r, RuleCheckResult) and r.passed is False and r.cites


def test_B_rule_check_all_items(impl):
    fn = impl("module_b_rules.tools", "rule_check")
    for cid in CASES:
        case = fakes.load_case(cid)
        for it in case.items:
            assert isinstance(_call(fn, case, it.item_id), RuleCheckResult)


def test_B_resolve_conflict_precedence(impl):
    case = fakes.load_case("S2")
    res = _call(impl("module_b_rules.tools", "rule_resolve"), case)
    assert isinstance(res, ResolveResult) and res.applicable_doc_ids
    conf = _call(impl("module_b_rules.tools", "rule_conflict"), case, res.applicable_doc_ids)
    assert all(isinstance(c, Conflict) and len(c.cites) >= 2 for c in conf)
    assert any("R_INSURANCE" in c.item_ids for c in conf), "S2 應偵測到保險衝突"
    ins = next(c for c in conf if "R_INSURANCE" in c.item_ids)
    p = _call(impl("module_b_rules.tools", "rule_precedence"), ins.cites)
    assert isinstance(p, PrecedenceResult) and p.status == "needs_human", "系級與上位衝突時不可自行選擇"


def test_B_citation_verify(impl):
    fn = impl("module_b_rules.tools", "citation_verify")
    ok = _call(fn, "SCH-IMPL-20250501:第4點")
    bad = _call(fn, "SCH-IMPL-20250501:第99點")
    assert isinstance(ok, CitationCheck) and ok.exists and not bad.exists


# ───── C ─────
def test_C_case_extract(impl):
    fn = impl("module_c_io.preprocess", "case_extract")
    for cid in CASES:
        gold = fakes.load_case(cid)
        got = _call(fn, gold.raw_text, cid)
        assert isinstance(got, Case)
        assert all(it.item_id in ITEM_CATALOG for it in got.items), "item_id 必須來自 ITEM_CATALOG"
        assert got.internship.credits == gold.internship.credits
        assert got.internship.hours == gold.internship.hours


def test_C_scope(impl):
    r = _call(impl("module_c_io.preprocess", "scope_check"), fakes.load_case("S2"), "這家公司錄取機率高嗎？")
    assert isinstance(r, ScopeResult) and r.in_scope is False


def test_C_render(impl):
    rep = FinalReport.model_validate(json.load(open(ROOT / "fixtures/final_report_S2.json", encoding="utf-8")))
    md = _call(impl("module_c_io.render", "report_render"), rep, fakes.load_case("S2"))
    assert isinstance(md, str) and "初步" in md and "待補" in md


# ───── D ─────
def _exec_view(cid):
    case = fakes.load_case(cid)
    ids = fakes.rule_resolve(case).applicable_doc_ids
    return ExecView(case=case, applicable_doc_ids=ids, conflicts=fakes.rule_conflict(case, ids),
                    rule_results=[fakes.rule_check(case, it.item_id) for it in case.items])


def test_D_executor(impl):
    fn = impl("module_d_exec.executor", "run_executor")
    for cid in CASES:
        v = _exec_view(cid)
        tools = {"regs_search": partial(fakes.regs_search, doc_ids=v.applicable_doc_ids),
                 "rule_check": fakes.rule_check}
        out = _call(fn, v, tools)
        assert isinstance(out, ExecOutput)
        assert {c.item_id for c in out.claims} == {it.item_id for it in v.case.items}, "每個要件都要有判定"
        assert all(c.cites for c in out.claims), "每個判定都要附條號"
        assert set(out.conflict_responses) >= {c.conflict_id for c in v.conflicts}, "衝突清單每一項都要回應"


# ───── E ─────
@pytest.mark.parametrize("search_ok", [True, False, None])
def test_E_check_output_search_ok_round_trip(search_ok):
    output = CheckOutput(reviews=[], completeness_ok=True, search_ok=search_ok)
    assert output.search_ok is search_ok
    encoded = output.model_dump_json()
    assert json.loads(encoded)["search_ok"] is search_ok
    assert CheckOutput.model_validate_json(encoded) == output


def test_E_check_output_legacy_payload_defaults_search_ok_to_none():
    output = CheckOutput.model_validate({"reviews": [], "completeness_ok": True})
    assert output.search_ok is None
    assert output.model_dump()["search_ok"] is None


def test_E_checker(impl):
    fn = impl("module_e_check.checker", "run_checker")
    for cid in CASES:
        ev = _exec_view(cid)
        claims = fakes.run_executor(ev, {"regs_search": partial(fakes.regs_search, doc_ids=ev.applicable_doc_ids),
                                         "rule_check": fakes.rule_check}).claims
        view = CheckView(**ev.model_dump(), exec_claims=[ClaimSummary(item_id=c.item_id, verdict=c.verdict, cites=c.cites) for c in claims])
        tools = {"regs_search_full": fakes.regs_search_full, "rule_check": fakes.rule_check,
                 "citation_verify": fakes.citation_verify}
        out = _call(fn, view, tools)
        assert isinstance(out, CheckOutput)
        assert {r.item_id for r in out.reviews} == {c.item_id for c in claims}


# ───── 資訊隔離（靜態檢查）─────
FORBIDDEN = {
    "module_d_exec": {"module_a_corpus", "module_b_rules", "module_e_check", "module_f_graph", "stubs"},
    "module_e_check": {"module_a_corpus", "module_b_rules", "module_d_exec", "module_f_graph", "stubs"},
}


@pytest.mark.parametrize("pkg", list(FORBIDDEN))
def test_isolation_imports(pkg):
    for py in (ROOT / pkg).glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                assert n.split(".")[0] not in FORBIDDEN[pkg], f"{py.name} 不可 import {n}（只能用 tools 參數）"
