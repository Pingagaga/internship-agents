"""以共用 fixture 檢查全 Fake 的逐要件結果與引用。"""

import json
from pathlib import Path

import pytest

from module_f_graph.graph import review_case
from stubs import fakes


_EXPECTED = json.loads(
    (Path(__file__).resolve().parents[1] / "fixtures" / "expected.json").read_text(encoding="utf-8")
)
_KNOWN_VERDICT_GAPS = {
    ("S2", "R_APPLICABLE_RULES"): "S2 Fake 只提供效力待確認的系級第8條",
    ("S2", "R_DEPT_SCHEDULE"): "S2 Fake 只引用現行的注意事項，沒有引用效力待確認的 2017 手冊",
}
_KNOWN_CITE_GAP = ("D01", "R_EMPLOYMENT_NATURE")


@pytest.fixture(scope="module", params=["S2", "N02", "D01"])
def fake_report(request):
    case = fakes.load_case(request.param)
    report, _ = review_case(case.raw_text, case.case_id, set("ABCDE"))
    return report


def test_fake_report_matches_fixture_overall_and_item_set(fake_report):
    expected = _EXPECTED[fake_report.case_id]
    assert fake_report.overall.value == expected["overall"]
    assert {item.item_id for item in fake_report.items} == expected["items"].keys()
    assert len(fake_report.items) == len(expected["items"])


def test_fake_report_matches_item_verdicts_and_required_citations(fake_report):
    case_id = fake_report.case_id
    expected = _EXPECTED[case_id]
    items = {item.item_id: item for item in fake_report.items}
    for item_id, verdict in expected["items"].items():
        if (case_id, item_id) not in _KNOWN_VERDICT_GAPS:
            assert items[item_id].verdict.value == verdict, item_id
    for item_id, cites in expected.get("must_cite_any", {}).items():
        if (case_id, item_id) != _KNOWN_CITE_GAP:
            assert set(items[item_id].cites).intersection(cites), item_id


@pytest.mark.parametrize(("case_id", "item_id"), [
    pytest.param(*gap, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason))
    for gap, reason in _KNOWN_VERDICT_GAPS.items()
])
def test_known_verdict_gaps(case_id, item_id):
    case = fakes.load_case(case_id)
    report, _ = review_case(case.raw_text, case_id, set("ABCDE"))
    item = next(item for item in report.items if item.item_id == item_id)
    assert item.verdict.value == _EXPECTED[case_id]["items"][item_id]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="D01 Fake 只提供 Q12，規則工具未提供事實認定候選條號")
def test_d01_employment_nature_expected_cite():
    case_id, item_id = _KNOWN_CITE_GAP
    case = fakes.load_case(case_id)
    report, _ = review_case(case.raw_text, case_id, set("ABCDE"))
    item = next(item for item in report.items if item.item_id == item_id)
    assert set(item.cites).intersection(_EXPECTED[case_id]["must_cite_any"][item_id])


@pytest.mark.parametrize("case_id", ["D06", "D07"])
def test_demo_case_text_matches_fixture(case_id):
    """Demo 用的申請文字與評測案例必須相同，正解才對得上。"""
    text = (Path(__file__).parent / "demo_cases" / f"{case_id}.txt").read_text(encoding="utf-8").strip()
    case = fakes.load_case(case_id)
    assert case.raw_text == text
    assert {item.item_id for item in case.items} == _EXPECTED[case_id]["items"].keys()
