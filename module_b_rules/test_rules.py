"""B 模組單元測試。執行：python -m pytest module_b_rules/test_rules.py"""
from __future__ import annotations

import re

import pytest

from common.contracts import ITEM_CATALOG, Case, Document, Level
from common.textnorm import parse_cite
from module_b_rules import check_rules, tools
from stubs import fakes

CASES = ["S2", "N02", "D01", "M01"]


def make_case(items=(), student=None, attachments=(), **internship) -> Case:
    """組一個只填必要欄位的案件，其餘欄位用合約的預設值。"""
    return Case.model_validate({
        "case_id": "T", "student": student or {}, "internship": internship,
        "attachments": list(attachments),
        "items": [{"item_id": i, "type": ITEM_CATALOG[i]["type"]} for i in items]})


UNDERGRAD = {"program": "學士", "grade": 4}
MASTER = {"program": "碩士", "grade": 2}


# ───── rule_check：時數門檻與邊界值 ─────

@pytest.mark.parametrize("credits,hours,passed,formula", [
    (4, 320, True, "320 ≤ 80 × 4 = 320"),
    (4, 321, False, "321 > 80 × 4 = 320"),
    (4, 320.5, False, "320.5 > 80 × 4 = 320"),
    (6, 600, False, "600 > 80 × 6 = 480"),
])
def test_hours_per_credit(credits, hours, passed, formula):
    r = tools.rule_check(make_case(credits=credits, hours=hours), "R_HOURS_PER_CREDIT")
    assert (r.applicable, r.passed, r.formula) == (True, passed, formula)
    assert r.cites == ["SCH-IMPL-20260423:第4點"] and not r.missing_fields


@pytest.mark.parametrize("hours,passed,formula", [(720, True, "720 ≤ 720"), (721, False, "721 > 720")])
def test_hours_per_term(hours, passed, formula):
    r = tools.rule_check(make_case(hours=hours), "R_HOURS_PER_TERM")
    assert (r.passed, r.formula) == (passed, formula)


def test_N02_formula():
    r = tools.rule_check(fakes.load_case("N02"), "R_HOURS_PER_CREDIT")
    assert r.passed is False and r.formula == "600 > 80 × 6 = 480"


@pytest.mark.parametrize("kw,passed,formula", [
    ({"hours_per_day": 8, "hours_per_week": 40}, True, "每日 8 ≤ 8；每週 40 ≤ 40"),
    ({"hours_per_day": 8.5, "hours_per_week": 40}, False, "每日 8.5 > 8；每週 40 ≤ 40"),
    ({"hours_per_day": 8, "hours_per_week": 41}, False, "每日 8 ≤ 8；每週 41 > 40"),
    # 沒寫每週時數，但每日時數與每週天數都寫明，可以相乘
    ({"hours_per_day": 6.7, "days_per_week": 5}, True, "每日 6.7 ≤ 8；每週 6.7 × 5 = 33.5 ≤ 40"),
    ({"hours_per_day": 8, "days_per_week": 6}, False, "每日 8 ≤ 8；每週 8 × 6 = 48 > 40"),
])
def test_daily_weekly(kw, passed, formula):
    r = tools.rule_check(make_case(**kw), "R_DAILY_WEEKLY")
    assert (r.passed, r.formula) == (passed, formula)


def test_daily_weekly_cites_follow_employment():
    def cites(employment):
        return tools.rule_check(make_case(hours_per_day=8, hours_per_week=40, employment=employment),
                                "R_DAILY_WEEKLY").cites
    assert cites("employment") == ["MOE-CONTRACT-EMP-20231228:第5條"]
    assert cites("non_employment") == ["MOE-CONTRACT-NONEMP-20231228:第5條"]
    assert len(cites("unknown")) == 2


# ───── rule_check：缺欄位（M01 情境，不依賴 fixtures/case_M01.json）─────

def test_null_credits_and_hours_never_judged():
    case = make_case(items=["R_HOURS_PER_CREDIT", "R_HOURS_PER_TERM"], student=UNDERGRAD,
                     semester="下", credits=None, hours=None)
    expected = {"R_HOURS_PER_CREDIT": ["credits", "hours"], "R_HOURS_PER_TERM": ["hours"],
                "R_DAILY_WEEKLY": ["hours_per_day", "hours_per_week"],
                "R_DEPT_SCHEDULE": ["credits", "days_per_week"]}
    for item_id, fields in expected.items():
        r = tools.rule_check(case, item_id)
        assert r.applicable is True and r.passed is None, item_id
        assert r.missing_fields == fields, item_id
        assert r.formula == "" and r.cites, item_id


@pytest.mark.parametrize("kw,missing", [({"credits": 4}, ["hours"]), ({"hours": 300}, ["credits"])])
def test_only_null_fields_are_listed(kw, missing):
    r = tools.rule_check(make_case(**kw), "R_HOURS_PER_CREDIT")
    assert r.passed is None and r.missing_fields == missing


def test_partial_violation_is_still_not_judged():
    """每日已超過 8 小時，但每週時數沒寫：規則要求缺欄位就不判 FAIL。"""
    r = tools.rule_check(make_case(hours_per_day=9), "R_DAILY_WEEKLY")
    assert r.passed is None and r.missing_fields == ["hours_per_week"]


def test_empty_case_never_raises():
    for item_id in ITEM_CATALOG:
        r = tools.rule_check(make_case(), item_id)
        assert r.item_id == item_id and r.passed is None


# ───── rule_check：系級課別 ─────

@pytest.mark.parametrize("student,semester,credits,days,passed,formula", [
    (UNDERGRAD, "下", 4, 3.5, True, "學分 4 = 4；每週天數 3.5 ≥ 3.5"),
    (UNDERGRAD, "下", 4, 3, False, "學分 4 = 4；每週天數 3 < 3.5"),
    (UNDERGRAD, "下", 6, 5, False, "學分 6 ≠ 4；每週天數 5 ≥ 3.5"),
    (MASTER, "上", 2, 5, True, "學分 2 = 2；每週天數 5 = 5"),
    (MASTER, "暑", 2, 3.5, False, "學分 2 = 2；每週天數 3.5 ≠ 5"),
])
def test_dept_schedule(student, semester, credits, days, passed, formula):
    r = tools.rule_check(make_case(student=student, semester=semester, credits=credits, days_per_week=days),
                         "R_DEPT_SCHEDULE")
    assert (r.passed, r.formula) == (passed, formula)
    assert "DEPT-HANDBOOK-20170101:p3" in r.cites


@pytest.mark.parametrize("student,semester", [
    ({"program": "學士", "grade": 3}, "上"),
    ({"program": "學士", "grade": 3}, None),          # 年級已不符合，學期沒寫也不影響
    ({"program": "碩士在職專班", "grade": 2}, "上"),    # 原文沒有提到在職專班
    ({"program": "學士", "grade": 4, "dept": "會計學系"}, "下"),
])
def test_dept_schedule_not_applicable(student, semester):
    r = tools.rule_check(make_case(student=student, semester=semester, credits=4, days_per_week=5), "R_DEPT_SCHEDULE")
    assert r.applicable is False and r.passed is None and r.formula


def test_dept_schedule_missing_grade():
    r = tools.rule_check(make_case(student={"program": "學士"}, semester="下", credits=4, days_per_week=5),
                         "R_DEPT_SCHEDULE")
    assert r.applicable is True and r.passed is None and r.missing_fields == ["grade"]


# ───── rule_check：境外生 ─────

@pytest.mark.parametrize("hours,passed,formula", [(20, True, "每週 20 ≤ 20"), (21, False, "每週 21 > 20")])
def test_foreign_employment(hours, passed, formula):
    r = tools.rule_check(make_case(student={"is_foreign": True}, employment="employment", hours_per_week=hours),
                         "R_FOREIGN_HOURS")
    assert (r.applicable, r.passed, r.formula) == (True, passed, formula)


@pytest.mark.parametrize("foreign,employment", [(False, "employment"), (False, "unknown"), (True, "non_employment")])
def test_foreign_not_applicable(foreign, employment):
    r = tools.rule_check(make_case(student={"is_foreign": foreign}, employment=employment, hours_per_week=40),
                         "R_FOREIGN_HOURS")
    assert r.applicable is False and r.passed is None


def test_foreign_unknown_employment_needs_info():
    r = tools.rule_check(make_case(student={"is_foreign": True}, hours_per_week=40), "R_FOREIGN_HOURS")
    assert r.applicable is True and r.passed is None and r.missing_fields == ["employment"]


# ───── rule_check：文件題與不做判斷的題 ─────

def test_contract_document():
    lack = tools.rule_check(make_case(attachments=["INTERN_PLAN"]), "R_CONTRACT")
    assert lack.passed is None and lack.missing_docs == ["CONTRACT"] and lack.cites
    ok = tools.rule_check(make_case(attachments=["CONTRACT"]), "R_CONTRACT")
    assert ok.passed is True and ok.missing_docs == []


@pytest.mark.parametrize("item_id", ["R_APPLICABLE_RULES", "R_INSURANCE", "R_ORG_QUALIFICATION", "R_EMPLOYMENT_NATURE"])
def test_text_and_fact_items_only_give_cites(item_id):
    r = tools.rule_check(fakes.load_case("D01"), item_id)
    assert r.applicable is True and r.passed is None and r.cites
    assert not r.missing_fields and not r.missing_docs


# ───── rule_check：機構評估效期（校級要點第5點第1款，以一學年為原則）─────

@pytest.mark.parametrize("eval_year,academic_year,expired", [
    (113, 115, True), (110, 115, True),
    (114, 115, False),    # 只差一學年：可能還在效期內，程式不判斷
    (115, 115, False), (116, 115, False),
    (None, 115, False), (113, None, False),   # 沒寫就不推測，維持原流程
])
def test_org_evaluation_validity(eval_year, academic_year, expired):
    r = tools.rule_check(make_case(org_eval_year=eval_year, academic_year=academic_year), "R_ORG_QUALIFICATION")
    assert r.applicable is True and r.passed is None and not r.missing_fields
    assert "SCH-IMPL-20260423:第5點第1款" in r.cites
    if expired:
        doc, = r.missing_docs
        assert f"{eval_year} 學年度" in doc and f"{academic_year} 學年度" in doc
    else:
        assert r.missing_docs == [] and r.formula == ""


def test_unknown_item_id():
    with pytest.raises(ValueError):
        tools.rule_check(make_case(), "R_NOT_EXIST")


# ───── rule_resolve ─────

def excluded_reasons(case):
    return {e["doc_id"]: e["reason"] for e in tools.rule_resolve(case).excluded}


def test_resolve_S2():
    res = tools.rule_resolve(fakes.load_case("S2"))
    why = excluded_reasons(fakes.load_case("S2"))
    assert "海外" in why["MOE-GUIDE-OVERSEAS-20231228"]
    assert "組織規程" in why["SCH-COMMITTEE-20230704"] and "組織規程" in why["DEPT-COMMITTEE-20140521"]
    assert "MOE-CONTRACT-EMP-20231228" in why["SCH-CONTRACT-EMP-20261206"]
    levels = {d.doc_id: d.level for d in tools._load_documents()}
    assert {levels[d] for d in res.applicable_doc_ids} == set(Level)          # 各層級都保留
    assert levels[res.applicable_doc_ids[0]] == Level.DEPT                    # 系級排最前面
    assert set(res.applicable_doc_ids) | set(why) == set(levels)              # 每份文件都有去處
    assert not set(res.applicable_doc_ids) & set(why)


@pytest.mark.parametrize("case", [fakes.load_case("D01"), fakes.load_case("S2")])
def test_resolve_keeps_both_contracts_when_type_uncertain(case):
    ids = tools.rule_resolve(case).applicable_doc_ids
    assert {"MOE-CONTRACT-EMP-20231228", "MOE-CONTRACT-NONEMP-20231228"} <= set(ids)


def test_resolve_drops_other_contract_when_type_certain():
    non = tools.rule_resolve(make_case(employment="non_employment")).applicable_doc_ids
    assert "MOE-CONTRACT-NONEMP-20231228" in non and "MOE-CONTRACT-EMP-20231228" not in non
    emp = tools.rule_resolve(make_case(employment="employment")).applicable_doc_ids
    assert "MOE-CONTRACT-EMP-20231228" in emp and "MOE-CONTRACT-NONEMP-20231228" not in emp


def test_resolve_overseas():
    ids = tools.rule_resolve(make_case(course_type="overseas")).applicable_doc_ids
    assert "MOE-GUIDE-OVERSEAS-20231228" in ids and "MOE-GUIDE-DOMESTIC-20231228" not in ids


@pytest.mark.parametrize("cid", CASES)
def test_rule_cites_stay_inside_applicable_docs(cid):
    """rule_check 提示的條號，必須是執行代理檢索得到的文件。"""
    case = fakes.load_case(cid)
    ids = tools.rule_resolve(case).applicable_doc_ids
    for item_id in ITEM_CATALOG:
        for cite in tools.rule_check(case, item_id).cites:
            assert parse_cite(cite)[0] in ids, f"{item_id} 引用了被排除的 {cite}"


# ───── rule_conflict ─────

def conflict_ids(case, doc_ids=None):
    ids = tools.rule_resolve(case).applicable_doc_ids if doc_ids is None else doc_ids
    return [c.conflict_id for c in tools.rule_conflict(case, ids)]


def test_S2_insurance_conflict_needs_human():
    case = fakes.load_case("S2")
    found = tools.rule_conflict(case, tools.rule_resolve(case).applicable_doc_ids)
    assert [c.conflict_id for c in found] == ["C1"] and found[0].item_ids == ["R_INSURANCE"]
    assert {"DEPT-IMPL-20141008:第4條", "SCH-IMPL-20260423:第9點第1款"} <= set(found[0].cites)
    p = tools.rule_precedence(found[0].cites)
    assert (p.status, p.preferred, p.basis) == ("needs_human", None, "DEPT_FIRST")


def test_conflict_needs_item_and_both_sides():
    assert conflict_ids(fakes.load_case("N02")) == []                       # 沒有審保險
    case = fakes.load_case("S2")
    assert conflict_ids(case, ["DEPT-IMPL-20141008"]) == []                 # 只有一邊
    only_school = tools.rule_conflict(case, ["DEPT-IMPL-20141008", "SCH-IMPL-20260423"])
    assert only_school[0].cites == ["DEPT-IMPL-20141008:第4條", "SCH-IMPL-20260423:第9點第1款"]


def test_master_schedule_conflict_only_for_master():
    items = ["R_DEPT_SCHEDULE", "R_HOURS_PER_CREDIT"]
    assert conflict_ids(make_case(items=items, student=MASTER)) == ["C2"]
    assert conflict_ids(make_case(items=items, student=UNDERGRAD)) == []    # 大四的兩條規定互相補充


# ───── rule_precedence ─────

def test_precedence_dept_first():
    p = tools.rule_precedence(["DEPT-IMPL-20141008:第4條", "SCH-IMPL-20260423:第9點第1款"])
    assert (p.status, p.preferred, p.basis) == ("needs_human", None, "DEPT_FIRST")


def test_precedence_higher_level():
    law = "MOE-LAW-COOP-20250623:第6-1條第1項第3款"
    p = tools.rule_precedence(["SCH-IMPL-20260423:第9點第1款", law])
    assert (p.status, p.preferred, p.basis) == ("resolved", law, "HIGHER_LEVEL")


def test_precedence_newer_version(monkeypatch):
    """目前語料沒有任何文件填 supersedes，用三個版本的測試文件驗證。"""
    def doc(doc_id, date, supersedes=()):
        return Document(doc_id=doc_id, doc_name="測試要點", level="SCHOOL", issuer="輔仁大學", date=date,
                        status="current", source_file="", supersedes=list(supersedes))
    docs = [doc("V1", "2020-01-01"), doc("V2", "2022-01-01", ["V1"]), doc("V3", "2024-01-01", ["V2"])]
    monkeypatch.setattr(tools, "_load_documents", lambda: docs)
    for cites in (["V1:第1點", "V3:第1點"], ["V3:第1點", "V2:第1點", "V1:第1點"]):
        p = tools.rule_precedence(cites)
        assert (p.status, p.preferred, p.basis) == ("resolved", "V3:第1點", "NEWER_VERSION")


@pytest.mark.parametrize("cites", [
    ["SCH-IMPL-20260423:第9點", "SCH-ACAD-INFO-20261027:p2"],     # 同為校級
    ["DEPT-IMPL-20141008:第4條", "DEPT-NOTICE-20261206:p1"],      # 同為系級
    ["SCH-IMPL-20260423:第9點", "NO-SUCH-DOC:第1條"],             # 查不到文件
    [],
])
def test_precedence_none(cites):
    p = tools.rule_precedence(cites)
    assert (p.status, p.preferred, p.basis) == ("needs_human", None, "NONE") and p.note


# ───── citation_verify ─────

@pytest.mark.parametrize("cite", [
    "SCH-IMPL-20260423:第4點", "SCH-IMPL-20260423:第四點", "SCH-IMPL-20260423：第 四 點第二款",
    "MOE-LAW-COOP-20250623:第6-1條第1項第3款", "MOE-LAW-COOP-20250623:第六條之一第一項第三款",
    "MOE-LAW-COOP-20250623:第6-1條第一項第三款", "MOE-FAQ-REVIEW-V3-20231228:Q12",
    # 規章庫只存了下層小段（第6-2條第1項第1款……），上層條號也算存在
    "MOE-LAW-COOP-20250623:第6-2條", "MOE-LAW-COOP-20250623:第六條之二第一項",
])
def test_citation_exists(cite):
    r = tools.citation_verify(cite)
    assert r.exists and r.cite == cite and r.status and r.level and 0 < len(r.excerpt) <= 200


@pytest.mark.parametrize("cite", [
    "SCH-IMPL-20260423:第99點", "NO-SUCH-DOC:第1條", "MOE-LAW-COOP-20250623:第6-9條",
    "MOE-FAQ-REVIEW-V3-20231228:Q123", "DEPT-NOTICE-20261206:p99",
    "SCH-IMPL-20260423:", "SCH-IMPL-20260423", "",
    "SCH-IMPL-20260423:第4",      # 條號沒寫完，不可當成第4點的上層
])
def test_citation_not_exists(cite):
    r = tools.citation_verify(cite)
    assert r.exists is False and r.status is None and r.level is None and r.excerpt == ""


def test_citation_parent_only():
    """第4點只有 4 款：第99款不算存在，但要看得出第4點是對的。"""
    assert tools.citation_verify("SCH-IMPL-20260423:第4點第4款").exists
    r = tools.citation_verify("SCH-IMPL-20260423:第4點第99款")
    assert (r.exists, r.exact_exists, r.parent_exists) == (False, False, True)


def test_every_parent_article_in_corpus_exists():
    """A 重新切塊後，任何切塊的上層條號都不可以被說成不存在。"""
    parents = set()
    for c in tools._corpus("load_chunks"):
        doc_id, art = parse_cite(c.cite)
        levels = re.findall(r"第[\d-]+[條點項款目]", art)
        parents |= {f"{doc_id}:{''.join(levels[:n])}" for n in range(1, len(levels))}
    assert parents and [p for p in sorted(parents) if not tools.citation_verify(p).exists] == []


def test_citation_reports_document_status():
    r = tools.citation_verify("DEPT-IMPL-20141008:第4條")
    assert r.status.value == "unverified" and r.level == Level.DEPT and "企業自訂" in r.excerpt


# ───── A 的資料檔還沒齊 ─────

def test_missing_registry_falls_back_to_seed_with_warning(monkeypatch):
    def broken(name, *args):
        raise FileNotFoundError("documents.csv")
    monkeypatch.setattr(tools, "_corpus", broken)
    with pytest.warns(UserWarning, match="documents.seed.csv"):
        assert len(tools._load_documents()) == 22
    with pytest.raises(FileNotFoundError):      # 切塊檔缺少時不可默默換成假資料
        tools.citation_verify("SCH-IMPL-20260423:第4點")


# ───── 規則表本身 ─────

def test_rule_tables_have_no_structure_problems():
    assert check_rules.structure_problems() == []


def test_rule_table_cites_all_exist_in_corpus():
    assert check_rules.missing_cites() == {}


def test_structure_check_catches_mistakes(monkeypatch):
    """確認檢查程式真的抓得到錯，而不是永遠回報沒問題。"""
    bad = {
        "rules.yaml": {"rules": [{"item_id": "R_CONTRACT", "type": "FACT", "cites": ["NO-SUCH-DOC:第1條"]}],
                       "document_scope": {}},
        "conflicts.yaml": {"conflicts": [{"conflict_id": "C1", "kind": "對立", "item_ids": ["R_X"],
                                          "summary": "該規定已失效", "cites": {"lower": [], "upper": ["SCH-IMPL-20260423:第4點"]}}]},
    }
    monkeypatch.setattr(tools, "_load_yaml", bad.__getitem__)
    text = "\n".join(check_rules.structure_problems())
    for expected in ("缺少要件 R_INSURANCE", "type 是 FACT", "NO-SUCH-DOC", "kind", "R_X", "cites.lower 是空的", "不允許的用詞"):
        assert expected in text


def test_outputs_never_say_invalid():
    for cid in CASES:
        case = fakes.load_case(cid)
        res = tools.rule_resolve(case)
        texts = [e["reason"] for e in res.excluded]
        texts += [tools.rule_check(case, i).formula for i in ITEM_CATALOG]
        for c in tools.rule_conflict(case, res.applicable_doc_ids):
            texts += [c.summary, tools.rule_precedence(c.cites).note]
        assert not any("無效" in t or "失效" in t for t in texts)
