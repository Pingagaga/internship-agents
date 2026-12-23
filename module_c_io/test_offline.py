"""C 模組範圍判斷與報告輸出的離線回歸測試，不呼叫 LLM。"""
from pathlib import Path
import pytest
from common.contracts import FinalReport
from stubs import fakes
from module_c_io.preprocess import scope_check
from module_c_io.render import report_render, _cites


@pytest.mark.parametrize("question, expected", [
    ("", True),
    ("實習300小時符合規定嗎？", True),
    ("保險由誰負責？", True),
    ("需要繳交哪些文件？", True),
    ("實習薪資有最低規定嗎？", True),
    ("哪家公司符合實習資格？", True),
    ("這家公司錄取機率高嗎？", False),
    ("推薦實習公司", False),
    ("實習薪水怎麼談？", False),
    ("如何談薪水？", False),
    ("汽車保險怎麼申請？", False),
    ("信用卡申請需要什麼文件？", False),
    ("今天晚餐要吃什麼？", False),
    ("可以提供勞資爭議法律意見嗎？", False),
])
def test_scope_boundaries(question, expected):
    result = scope_check(fakes.load_case("S2"), question)
    assert result.in_scope is expected
    if not expected:
        assert "不在審查範圍" in result.reason
        assert question in result.out_of_scope_questions


def test_cite_keeps_subarticle():
    assert _cites(["X:第6-1條第1項第3款"], {"X": "測試文件"}) == "測試文件 第6-1條第1項第3款"


def test_report_sections():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "final_report_S2.json"
    report = FinalReport.model_validate_json(path.read_text(encoding="utf-8"))
    md = report_render(report, fakes.load_case("S2"))
    for text in ("初步判定", "| 要件 | 判定 | 信心等級 | 依據 | 理由 |", "## 待補件清單", "## 需人工確認", "執行代理", "查核代理"):
        assert text in md
    assert "已失效" not in md and "無效" not in md

def test_m01_missing_hours_and_credits():
    from module_c_io.preprocess import _build_case

    gold = fakes.load_case("M01")
    case = _build_case(
        gold.model_dump(), gold.raw_text, gold.case_id
    )

    ids = {item.item_id for item in case.items}

    assert case.internship.credits is None
    assert case.internship.hours is None
    assert "R_HOURS_PER_CREDIT" in ids
    assert "R_HOURS_PER_TERM" in ids


@pytest.mark.parametrize("value, expected", [
    (113, 113), ("113", 113), ("113學年度", 113), ("民國113學年度", 113), ("一百一十三學年度", 113),
    (None, None), ("未知", None),
])
def test_org_eval_year(value, expected):
    from module_c_io.preprocess import _build_case, _prompt

    data = fakes.load_case("S2").model_dump()
    data["internship"]["org_eval_year"] = value
    assert _build_case(data, "x", "T").internship.org_eval_year == expected
    del data["internship"]["org_eval_year"]   # 模型漏填這個欄位時不可出錯
    assert _build_case(data, "x", "T").internship.org_eval_year is None
    assert "org_eval_year" in _prompt("x")
