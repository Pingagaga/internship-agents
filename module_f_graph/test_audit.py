"""驗證可追溯紀錄、Demo 入口與證據查閱。"""

import json

import pytest

from common import llm
from common.contracts import (
    CheckOutput, CheckQuery, Claim, DocStatus, ExecOutput, ItemType, Review, RuleCheckResult, Verdict,
)
from module_f_graph import audit, demo
from module_f_graph.graph import review_case, review_case_recorded
from module_f_graph.run_eval import run_evaluation
from stubs import fakes

ALL_FAKES = set("ABCDE")
CITE = "SCH-IMPL-20260423:第4點"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def disagreement(monkeypatch):
    """執行代理判符合、查核代理兩輪都判不符合。"""
    case = fakes.load_case("N02")
    item = case.items[0].model_copy(update={"type": ItemType.RULE_TEXT})
    case = case.model_copy(update={"items": [item]})

    def executor(view, tools):
        tools["regs_search"]("執行代理的查詢", k=2)
        return ExecOutput(claims=[Claim(item_id=item.item_id, verdict=Verdict.PASS, cites=[CITE],
                                        reasoning="執行理由")])

    def checker(view, tools):
        query = f"查核第{view.round}輪查詢"
        tools["regs_search_full"](query, k=2)
        tools["regs_search_full"]("沒有回報的查詢", k=1)
        return CheckOutput(
            reviews=[Review(item_id=item.item_id, verdict=Verdict.FAIL, agrees=False, cites=[CITE],
                            feedback=f"第{view.round}輪不同意")],
            completeness_ok=True, search_ok=True,
            queries=[CheckQuery(item_id=item.item_id, query=query, source="llm")],
        )

    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "rule_check", lambda *_: RuleCheckResult(item_id=item.item_id, applicable=True))
    monkeypatch.setattr(fakes, "run_executor", executor)
    monkeypatch.setattr(fakes, "run_checker", checker)
    return case


def test_record_keeps_both_rounds_with_queries_evidence_and_actors(disagreement, tmp_path):
    report, _, path = review_case_recorded(disagreement.raw_text, "N02", ALL_FAKES, output_root=tmp_path)
    record = _load(path)
    checks = [step for step in record["steps"] if step["node"] == "checker"]
    rulings = [step for step in record["steps"] if step["node"] == "adjudicate"]

    assert [step["round"] for step in checks] == [1, 2]
    assert [step["reviews"][0]["feedback"] for step in checks] == ["第1輪不同意", "第2輪不同意"]
    assert [step["searches"][0]["query"] for step in checks] == ["查核第1輪查詢", "查核第2輪查詢"]
    assert all(step["searches"][0]["source"] == "llm" for step in checks)
    assert all(step["searches"][1]["source"] == "unreported" for step in checks)
    for step in checks:
        assert step["actor"] == "查核代理"
        for search in step["searches"]:
            assert search["evidence_ids"] and set(search["evidence_ids"]) <= set(record["evidence"])
    assert all(entry["text"] for entry in record["evidence"].values())

    assert "退回查核代理" in rulings[0]["next"] and rulings[0]["dispute_cards"]
    assert "轉人工" in rulings[1]["next"] and not rulings[1]["dispute_cards"]
    assert checks[1]["received_dispute_cards"] == rulings[0]["dispute_cards"]
    assert all(step["actor"].startswith("程式") for step in record["steps"]
               if step["node"] not in {"executor", "checker"})
    assert record["final"] == report.model_dump(mode="json")
    assert record["simulated"] is True
    markdown = path.with_suffix(".md").read_text(encoding="utf-8")
    assert "模擬執行" in markdown and "查核第2輪查詢" in markdown


def test_checker_input_in_record_excludes_executor_reasoning(disagreement, tmp_path):
    record = _load(review_case_recorded(disagreement.raw_text, "N02", ALL_FAKES, output_root=tmp_path)[2])
    check = next(step for step in record["steps"] if step["node"] == "checker")
    assert set(check["received_claims"][0]) == {"item_id", "verdict", "cites"}


def test_recording_does_not_change_the_report(tmp_path):
    raw = fakes.load_case("S2").raw_text
    plain, _ = review_case(raw, "S2", ALL_FAKES)
    recorded, _, first = review_case_recorded(raw, "S2", ALL_FAKES, output_root=tmp_path)
    _, _, second = review_case_recorded(raw, "S2", ALL_FAKES, output_root=tmp_path)
    assert recorded == plain
    assert first != second and first.exists() and second.exists()


def test_failure_saves_finished_steps_without_error_text(monkeypatch, tmp_path):
    def broken(*_):
        llm.FAILED_ATTEMPTS.append({"kind": "test"})
        raise RuntimeError("SECRET-KEY-IN-MESSAGE")

    monkeypatch.setattr(llm, "FAILED_ATTEMPTS", [])
    monkeypatch.setattr(fakes, "run_checker", broken)
    with pytest.raises(RuntimeError):
        review_case_recorded(fakes.load_case("S2").raw_text, "S2", ALL_FAKES, output_root=tmp_path)
    path, = (tmp_path / "audit").glob("*.json")
    text = path.read_text(encoding="utf-8")
    record = json.loads(text)
    assert "SECRET-KEY" not in text
    assert record["status"] == "中途失敗：RuntimeError" and record["final"] is None
    assert [step["node"] for step in record["steps"]][-2:] == ["executor", "checker"]
    assert record["steps"][-1]["error"] == "RuntimeError"
    assert record["totals"]["failed_attempts"] == 1


@pytest.mark.parametrize(("total", "expected"), [(30, 30), (None, None)])
def test_tokens_are_attributed_and_missing_totals_stay_unknown(monkeypatch, tmp_path, total, expected):
    original = fakes.run_checker

    def checker(view, tools):
        llm._record("查核-判定", 20, 10, 0.1, total_tokens=total)
        return original(view, tools)

    monkeypatch.setattr(llm, "CALLS", [])
    monkeypatch.setattr(fakes, "run_checker", checker)
    record = _load(review_case_recorded(
        fakes.load_case("N02").raw_text, "N02", ALL_FAKES, output_root=tmp_path)[2])
    by_node = {step["node"]: step["llm"] for step in record["steps"]}
    assert (by_node["checker"]["calls"], by_node["checker"]["input_tokens"]) == (1, 20)
    assert by_node["executor"]["calls"] == 0
    assert record["totals"]["total_tokens"] == expected


def test_simulated_demo_reaches_second_round_and_restores_services(tmp_path, capsys):
    before = (llm._init, llm._generate, llm.BACKEND)
    assert demo.main(["--simulate", "--output-root", str(tmp_path)]) == 0
    assert (llm._init, llm._generate, llm.BACKEND) == before
    path, = (tmp_path / "audit").glob("模擬_*.json")
    record = _load(path)
    assert [step["round"] for step in record["steps"] if step["node"] == "checker"] == [1, 2]
    org = next(item for item in record["final"]["items"] if item["item_id"] == "R_ORG_QUALIFICATION")
    assert (org["verdict"], org["confidence"]) == ("DISPUTED", "LOW")
    assert "寫好的腳本" in capsys.readouterr().out


def test_live_demo_without_key_stops_before_running(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(llm, "BACKEND", "aistudio")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert demo.main(["--output-root", str(tmp_path)]) == 2
    assert "GOOGLE_API_KEY" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_evidence_lookup_opens_original_text(capsys):
    assert demo.main(["--evidence", "MOE-LAW-COOP-20250623#30"]) == 0
    shown = capsys.readouterr().out
    assert "重大職業災害" in shown and "data/raw/" in shown.replace("\\", "/") and "找不到檔案" not in shown
    assert demo.main(["--evidence", "NOPE#1"]) == 2


def test_threshold_reason_separates_calculation_from_unverified_basis(monkeypatch):
    case = fakes.load_case("N02")
    case = case.model_copy(update={"items": [case.items[1]]})
    original = fakes.citation_verify
    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "citation_verify", lambda cite: original(cite).model_copy(
        update={"status": DocStatus.UNVERIFIED}))
    item = review_case(case.raw_text, "N02", ALL_FAKES)[0].items[0]
    assert item.verdict == Verdict.DISPUTED
    assert "規則計算符合（600 ≤ 720）" in item.reason and "效力待確認" in item.reason


def test_evaluation_saves_logs_for_both_required_run_modes(tmp_path):
    output = run_evaluation(output_root=tmp_path, case_ids=["S2"])
    names = [path.name for path in (output / "audit").glob("*.json")]
    assert any("S2_executor_" in name for name in names) and any("S2_full_" in name for name in names)


@pytest.mark.parametrize(("args", "expected"), [
    ([], "D07"), (["--case", "D02"], "D02"), (["--simulate"], "D02"),
])
def test_demo_default_case(monkeypatch, tmp_path, args, expected):
    seen = []

    def record(text, case_id, **_):
        seen.append(case_id)
        raise RuntimeError("測試只確認選到的案例")

    monkeypatch.setattr(llm, "_get_key", lambda: "test")
    monkeypatch.setattr(demo, "review_case_recorded", record)
    assert demo.main([*args, "--output-root", str(tmp_path)]) == 1
    assert seen == [expected]


def test_record_keeps_fact_checks_version_and_both_reasons(disagreement, monkeypatch, tmp_path):
    """逐條核對照模型原樣保存，且只記在當輪查核代理的步驟。"""
    case = disagreement.model_copy(deep=True)
    case.internship.facts = ["  ", "系上尚未評估機構", "已附合約"]
    inner = fakes.run_checker

    def checker(view, tools):
        facts = [{"fact": "F1. 系上尚未評估機構", "cite": CITE, "result": "不符" if view.round == 1 else "待確認"},
                 {"fact": "F2", "cite": "", "result": "無關"}, "格式錯誤"]
        llm.REPLIES.append({"kind": "查核-查詢", "text": '{"reviews": [{"fact_checks": [{"fact": "不應出現"}]}]}'})
        llm.REPLIES.append({"kind": "查核-判定", "text": "不是 JSON"})
        llm.REPLIES.append({"kind": "查核-補填", "text": json.dumps(
            {"reviews": [{"item_id": case.items[0].item_id, "fact_checks": facts}]}, ensure_ascii=False)})
        return inner(view, tools)

    monkeypatch.setattr(fakes, "case_extract", lambda *_: case)
    monkeypatch.setattr(fakes, "run_checker", checker)
    report, _, path = review_case_recorded(case.raw_text, "N02", ALL_FAKES, output_root=tmp_path)
    llm.reset_calls()
    record = _load(path)
    first, second = [step["fact_checks"] for step in record["steps"] if step["node"] == "checker"]

    assert [(fact["case_fact"], fact["result"]) for fact in first] == [("系上尚未評估機構", "不符"), ("已附合約", "無關")]
    assert [fact["result"] for fact in second] == ["待確認", "無關"]
    assert all(fact["asked_again"] for fact in first)
    assert record["code_version"]
    reason = report.items[0].reason
    assert "執行代理判「符合」" in reason and "查核代理判「不符合」" in reason and "第2輪不同意" in reason
    markdown = path.with_suffix(".md").read_text(encoding="utf-8")
    assert "| 系上尚未評估機構 | 不符 |" in markdown and "程式版本" in markdown


def test_code_version_unknown_without_git(monkeypatch):
    monkeypatch.setattr(audit.subprocess, "run", lambda *_, **__: (_ for _ in ()).throw(FileNotFoundError()))
    assert audit.code_version() == "未知"
