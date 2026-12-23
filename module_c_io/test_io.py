"""C 模組：原始申請文字與口語／正式改寫的真實模型測試。"""
import json
import re
from pathlib import Path

import pytest

from common.contracts import ITEM_CATALOG
from common.llm import CALLS
from module_c_io.preprocess import case_extract

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = Path(__file__).resolve().parent / "samples"

# 預期值以 raw_text 為準，不以 fixture 中原文未提及的補充欄位為準。
EXPECTED = {
    "S2": (4, 300, "unknown", {"INTERN_PLAN"}),
    "N02": (6, 600, "unknown", set()),
    "D01": (4, 300, "non_employment", {"INTERN_PLAN", "CONTRACT", "INSURANCE_PROOF"}),
}


def get_text(cid, style):
    if style == "original":
        path = ROOT / "fixtures" / f"case_{cid}.json"
        return json.loads(path.read_text(encoding="utf-8"))["raw_text"]
    return (SAMPLES / f"{cid}_{style}.txt").read_text(encoding="utf-8").strip()


def assert_facts(cid, facts):
    # 保留語意一致的改寫空間；這是關鍵字檢查，不是完整語意驗證。
    text = re.sub(r"\s+", "", " ".join(facts)).upper()
    assert facts, "不得漏掉原文中的案件事實"
    if cid == "S2":
        for word in ("薪資", "保險", "企業", "自訂|自行訂|自己訂", "合約|契約", "投保證明"):
            assert re.search(word, text), f"facts 缺少：{word}"
        assert re.search(r"未附|沒附|未檢附|尚未|只有|僅|只附", text), "facts 缺少附件狀態"
    elif cid == "N02":
        assert re.search(r"6|六", text) and "學分" in text
        assert re.search(r"600|六百", text) and "小時" in text
    else:
        for word in ("非僱傭", "客服電話", "KPI", "考核", "遲到", "扣", "津貼"):
            assert word in text, f"facts 缺少：{word}"


@pytest.mark.parametrize("cid", ["S2", "N02", "D01"])
@pytest.mark.parametrize("style", ["original", "casual", "formal"])
def test_case_extract_variants(cid, style):
    raw = get_text(cid, style)
    before = len(CALLS)
    case = case_extract(raw, cid)
    t = case.internship
    credits, hours, employment, attachments = EXPECTED[cid]
    assert case.case_id == cid and case.raw_text == raw
    assert t.credits == credits
    assert t.hours == hours
    assert t.employment == employment
    assert set(case.attachments) == attachments
    assert_facts(cid, t.facts)

    # 每筆原文都未提供這些數值：不得從其他 fixture 補造。
    assert case.student.admission_year is None
    for key in ("weeks", "hours_per_day", "hours_per_week"):
        assert getattr(t, key) is None, f"捏造欄位：{key}"
    if cid == "S2":
        assert case.student.grade == 4
        assert case.student.dept == "資訊管理學系"
        assert t.academic_year == 115 and t.semester == "下"
        assert t.days_per_week == 3.5
        assert t.job_description == ""
    elif cid == "D01":
        assert case.student.grade == 4
        assert case.student.dept == "資訊管理學系"
        assert case.student.program == "學士"
        assert t.academic_year == 115 and t.semester == "下"
        assert t.days_per_week == 3.5
        assert t.course_type == "domestic"
        assert "客服中心公司" in t.org_name
        assert "客服" in t.job_description
    else:
        assert case.student.grade is None
        assert t.academic_year is None and t.semester is None
        assert t.days_per_week is None
        assert t.org_name == ""
        if cid == "N02":
            assert t.job_description == ""

    expected_items = {"R_APPLICABLE_RULES", "R_INSURANCE", "R_CONTRACT"}
    if cid in ("S2", "N02", "D01"):
        expected_items |= {"R_HOURS_PER_CREDIT", "R_HOURS_PER_TERM"}
    if cid in ("S2", "D01"):
        expected_items |= {"R_DEPT_SCHEDULE", "R_EMPLOYMENT_NATURE", "R_ORG_QUALIFICATION"}
    assert {item.item_id for item in case.items} == expected_items
    assert all(item.type == ITEM_CATALOG[item.item_id]["type"] for item in case.items)
    assert 1 <= len(CALLS) - before <= 2, "每案最多一次呼叫加一次重試"


def test_D01_missing_fields():
    """保留原版 D01，確認缺漏欄位不會被新版 fixture 或案件代號補造。"""
    raw = '實習契約標示為非僱傭型，但學生實際須獨立接聽客服電話、依 KPI 接受考核，並因遲到遭扣除津貼。'
    before = len(CALLS)
    case = case_extract(raw, "D01")
    t = case.internship
    assert case.case_id == "D01" and case.raw_text == raw
    assert case.student.grade is None and case.student.admission_year is None
    for key in ("credits", "hours", "academic_year", "semester", "days_per_week", "weeks", "hours_per_day", "hours_per_week"):
        assert getattr(t, key) is None, f"捏造欄位：{key}"
    assert t.org_name == ""
    assert t.employment == "non_employment"
    assert case.attachments == []
    assert_facts("D01", t.facts)
    assert {item.item_id for item in case.items} == {
        "R_APPLICABLE_RULES",
        "R_INSURANCE",
        "R_CONTRACT",
        "R_EMPLOYMENT_NATURE",
        "R_HOURS_PER_TERM",
        "R_HOURS_PER_CREDIT",
    }
    assert 1 <= len(CALLS) - before <= 2