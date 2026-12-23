"""驗證消融路由、評測報表與模型呼叫上限。"""

import csv
import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from common import llm
from common.contracts import Conflict
from module_c_io import preprocess
from module_f_graph.eval_reports import complete_token_sum, write_reports
from module_f_graph.graph import _build_graph, _initial_state, review_case
from module_f_graph.run_eval import Run, _call_budget, _evaluate, run_evaluation
from stubs import fakes


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_fake_evaluation_runs_distinct_modes_and_writes_reports(tmp_path, monkeypatch):
    original_executor, original_checker = fakes.run_executor, fakes.run_checker
    unchecked = []
    normal_questions = []

    def assert_neutral(view):
        data = view.model_dump_json()
        assert view.rule_results == []
        for leaked in ("80 小時", "80小時", "八十小時", "480", "720 小時"):
            assert leaked not in data

    def executor(view, tools):
        if "rule_check" not in tools:
            unchecked.append("executor")
            assert_neutral(view)
        elif view.case.case_id == "N02":
            normal_questions.append(view.case.items[0].question)
        return original_executor(view, tools)

    def checker(view, tools):
        if "rule_check" not in tools:
            unchecked.append("checker")
            assert_neutral(view)
            assert view.round == 1
        return original_checker(view, tools)

    def unexpected_interrupt(*args):
        pytest.fail("評測不得暫停")

    monkeypatch.setattr(fakes, "run_executor", executor)
    monkeypatch.setattr(fakes, "run_checker", checker)
    monkeypatch.setattr("module_f_graph.graph.interrupt", unexpected_interrupt)
    path = run_evaluation(output_root=tmp_path, case_ids=["S2", "N02", "D01"])
    rows = _csv(path / "cases.csv")
    n02 = {row["mode"]: row for row in rows if row["case_id"] == "N02"}
    assert len(rows) == 13
    assert all(row["llm_calls"] == row["input_plus_output_tokens"] == "0" and not row["error"] for row in rows)
    assert all(row["thoughts_tokens"] == row["provider_total_tokens"] == "" for row in rows)
    assert all(row["finish_reason"] == row["max_output_tokens"] == "[]" for row in rows)
    assert n02["baseline"]["simulated_calls"] == "1"
    assert n02["baseline"]["nodes"] == "retrieve > single_model"
    assert n02["executor"]["nodes"].endswith(" > executor")
    assert n02["checker"]["nodes"].endswith(" > executor > checker")
    assert n02["full"]["nodes"].endswith(" > adjudicate > finalize")
    assert unchecked == ["executor", "checker"]
    assert normal_questions and all(q == fakes.load_case("N02").items[0].question for q in normal_questions)
    assert n02["checker_no_rule"]["checker_hours_per_credit"]
    assert n02["full"]["overall_ok"] == "True"
    items = _csv(path / "items.csv")
    hours = next(row for row in items if row["mode"] == "full" and row["case_id"] == "N02"
                 and row["item_id"] == "R_HOURS_PER_CREDIT")
    assert hours["verdict_ok"] == hours["citation_ok"] == "True"
    assert [row["confidence"] for row in _csv(path / "confidence.csv")] == ["HIGH", "MEDIUM"]
    assert "N02 關閉 rule_check" in (path / "summary.md").read_text(encoding="utf-8")


def test_formal_comparison_shares_c_output_without_skipping_standalone_extraction(tmp_path, monkeypatch):
    source = fakes.load_case("N02")
    payload = source.model_dump(mode="json", include={"student", "internship", "attachments"})
    payload["internship"]["weeks"] = None
    extracted = preprocess._build_case(payload, source.raw_text, source.case_id)
    ids = [item.item_id for item in extracted.items]
    assert set(ids) > {item.item_id for item in source.items}

    def extract(*args, **kwargs):
        llm._begin_attempt()
        llm._record("C.case_extract", 10, 5, 0.0, total_tokens=16)
        return payload

    def baseline(prompt, **kwargs):
        llm._begin_attempt()
        body = json.loads(prompt.split("\n", 1)[1])
        assert body["application"] == source.raw_text
        assert body["case_facts"] == extracted.model_dump(
            mode="json", include={"student", "internship", "attachments"},
        )
        assert [item["item_id"] for item in body["items"]] == ids
        llm._record("F.eval.baseline", 20, 6, 0.0, total_tokens=30)
        return json.dumps([{"item_id": item["item_id"], "verdict": "INSUFFICIENT", "cites": []}
                           for item in body["items"]])

    executor, checker = fakes.run_executor, fakes.run_checker
    observed = []
    ablation_agents = []

    def observe(view, tools, agent):
        if "rule_check" in tools:
            observed.append(view.case.model_dump())
            return
        ablation_agents.append(agent)
        assert [item.item_id for item in view.case.items] == ids
        assert (view.case.internship.credits, view.case.internship.hours) == (6, 600)
        assert not view.rule_results and not view.conflicts
        assert not any(marker in view.model_dump_json() for marker in (
            "80 小時", "720 小時", "八十小時", "七百二十小時", "480", "600 >",
        ))

    def run_executor(view, tools):
        observe(view, tools, "executor")
        return executor(view, tools)

    def run_checker(view, tools):
        observe(view, tools, "checker")
        if "rule_check" not in tools:
            assert set(tools) == {"regs_search_full", "citation_verify"}
            assert all(set(claim.model_dump()) == {"item_id", "verdict", "cites"}
                       for claim in view.exec_claims)
        return checker(view, tools)

    extract = Mock(side_effect=extract)
    monkeypatch.setattr(preprocess, "llm_json", extract)
    monkeypatch.setattr(llm, "llm", baseline)
    monkeypatch.setattr(llm, "CALLS", [])
    monkeypatch.setattr(llm, "FAILED_ATTEMPTS", [])
    monkeypatch.setattr(fakes, "run_executor", run_executor)
    monkeypatch.setattr(fakes, "run_checker", run_checker)
    modules = dict.fromkeys("ABCDE", fakes) | {"C": preprocess}
    monkeypatch.setattr("module_f_graph.run_eval.load_modules", lambda *_: modules)
    monkeypatch.setattr("module_f_graph.graph.load_modules", lambda *_: modules)

    output = run_evaluation(output_root=tmp_path, case_ids=["N02"], live=True)
    extract.assert_called_once()
    rows = _csv(output / "cases.csv")
    assert {row["mode"] for row in rows} == {"baseline", "executor", "checker", "full", "checker_no_rule"}
    assert all(json.loads(row["input_item_ids"]) == ids for row in rows)
    assert all(row["overall_comparable"] == "False" and not row["overall_ok"] for row in rows)
    by_mode = {row["mode"]: row for row in rows}
    assert by_mode["checker_no_rule"]["nodes"].endswith(" > executor > checker")
    assert by_mode["checker_no_rule"]["checker_hours_per_credit"]
    assert ablation_agents == ["executor", "checker"]
    assert by_mode["baseline"]["llm_attempts"] == "1"
    assert all(not row["error"] for row in rows)
    items = _csv(output / "items.csv")
    fixture_ids = {item.item_id for item in source.items}
    for mode in by_mode:
        assert {row["item_id"] for row in items if row["mode"] == mode} == set(ids)
    unlabeled = [row for row in items if row["item_id"] not in fixture_ids]
    assert unlabeled and all(row["expected_verdict"] == row["verdict_ok"] == row["correct"] == ""
                             for row in unlabeled)
    assert all(row["expected_items"] == str(len(fixture_ids)) for row in rows)
    prep, = _csv(output / "preprocessing.csv")
    assert prep["llm_attempts"] == prep["llm_calls"] == "1"
    assert prep["provider_total_tokens"] == "16"
    assert sum(int(row["llm_attempts"]) for row in rows) == 1
    assert sum(int(row["llm_calls"]) for row in rows) == 1
    assert sum(int(row["provider_total_tokens"] or 0) for row in rows) == 30
    assert len(llm.CALLS) == 2 and sum(row["total_tokens"] for row in llm.CALLS) == 46
    assert len(observed) >= 5 and all(case == extracted.model_dump() for case in observed)

    review_case(source.raw_text, source.case_id)
    assert extract.call_count == 2


def test_shared_extraction_failure_is_reported_without_fixture_fallback(tmp_path, monkeypatch):
    extract = Mock(side_effect=RuntimeError("private diagnostic"))
    modules = {"C": SimpleNamespace(case_extract=extract)}
    monkeypatch.setattr("module_f_graph.run_eval.load_modules", lambda *_: modules)
    monkeypatch.setattr("module_f_graph.run_eval._evaluate", Mock(side_effect=AssertionError("must skip")))
    output = run_evaluation(output_root=tmp_path, case_ids=["N02"], live=True)

    extract.assert_called_once()
    prep, = _csv(output / "preprocessing.csv")
    assert prep["error"] == "RuntimeError"
    assert all(row["error"] == "CaseExtractionFailed" for row in _csv(output / "cases.csv"))
    assert "private diagnostic" not in (output / "preprocessing.csv").read_text(encoding="utf-8-sig")


def test_comparison_reserves_shared_attempts_before_sending(monkeypatch):
    def baseline(*args, **kwargs):
        llm._begin_attempt()

    monkeypatch.setattr("module_f_graph.run_eval._baseline", Mock(side_effect=baseline))
    result = _evaluate(fakes.load_case("N02"), "baseline", {"A": fakes}, live=True, shared_attempts=12)
    assert result.error == "Budget"
    assert result.llm_attempts == 0


def test_no_rule_projects_c_output_only_at_agent_boundary(monkeypatch):
    case = fakes.load_case("N02")
    payload = case.model_dump(mode="json", include={"student", "internship", "attachments"})
    leaked = "每學分 80 小時、單學期七百二十小時，預填 FAIL"
    # These are free-text fields C can copy from an application or a model response.
    payload["student"]["dept"] = leaked
    payload["internship"].update(org_name=leaked, job_description=leaked, facts=[leaked])
    monkeypatch.setattr(preprocess, "llm_json", lambda *args, **kwargs: payload)
    raw = f"{case.raw_text}\n{leaked}"
    extracted = preprocess.case_extract(raw, case.case_id)
    original = extracted.model_dump()
    monkeypatch.setattr(fakes, "case_extract", Mock(return_value=extracted))
    conflict = Conflict(conflict_id="C_TEST", topic=leaked, summary=leaked,
                        item_ids=["R_HOURS_PER_CREDIT"],
                        cites=["SCH-IMPL-20250501:第4點"])
    monkeypatch.setattr(fakes, "rule_conflict", Mock(return_value=[conflict]))
    real_rule = Mock(wraps=fakes.rule_check)
    monkeypatch.setattr(fakes, "rule_check", real_rule)

    views = {}
    original_executor, original_checker = fakes.run_executor, fakes.run_checker
    rule_text = "八十小時"

    def inspect(view, tools, agent):
        views[agent] = view
        if "rule_check" in tools:
            assert view.case.model_dump() == original
            assert view.conflicts == [conflict]
            assert view.rule_results
            return

        actual = view.case
        serialized = view.model_dump_json()
        assert not view.conflicts and not view.rule_results
        assert all(word not in serialized for word in (
            "80 小時", "80小時", "八十小時", "720 小時", "720小時", "七百二十小時", "預填",
        ))
        assert actual.raw_text == ""
        assert actual.internship.credits == 6 and actual.internship.hours == 600
        assert actual.internship.facts == ["申請學分 6 學分", "實習總時數 600 小時"]
        assert actual.attachments == extracted.attachments
        assert actual.case_id == extracted.case_id
        assert view.applicable_doc_ids
        questions = {item.item_id: item.question for item in actual.items}
        assert questions["R_HOURS_PER_CREDIT"] == "每學分實習時數應符合哪些規定？"
        assert questions["R_HOURS_PER_TERM"] == "單學期實習總時數應符合哪些規定？"
        query = questions["R_HOURS_PER_CREDIT"]
        if agent == "executor":
            assert set(tools) == {"regs_search"}
            hits = tools["regs_search"](query)
        else:
            assert set(tools) == {"regs_search_full", "citation_verify"}
            assert all(set(claim.model_dump()) == {"item_id", "verdict", "cites"}
                       for claim in view.exec_claims)
            hits = tools["regs_search_full"](query)
        assert any(rule_text in hit.text for hit in hits)

    def executor(view, tools):
        inspect(view, tools, "executor")
        return original_executor(view, tools)

    def checker(view, tools):
        inspect(view, tools, "checker")
        return original_checker(view, tools)

    monkeypatch.setattr(fakes, "run_executor", executor)
    monkeypatch.setattr(fakes, "run_checker", checker)
    modes = set("ABCDE")
    graph = _build_graph(case.case_id, modes, interactive=False, stop_after="checker",
                         rule_check_enabled=False)
    state = graph.invoke(_initial_state(raw))
    assert set(views) == {"executor", "checker"}
    assert not real_rule.called
    assert state["case"].model_dump() == extracted.model_dump() == original

    views.clear()
    full = _build_graph(case.case_id, modes, interactive=False)
    full_state = full.invoke(_initial_state(raw))
    assert set(views) == {"executor", "checker"}
    assert real_rule.called and full_state["final"].case_id == case.case_id
    assert full_state["case"].model_dump() == extracted.model_dump() == original


def test_reports_share_cleaned_checker_citations(tmp_path, monkeypatch):
    original_checker = fakes.run_checker
    valid = "SCH-IMPL-20250501:第4點"
    malformed = "SECRET_TEST_SNIPPET"

    def checker(view, tools):
        output = original_checker(view, tools)
        if "rule_check" not in tools:
            review = next(row for row in output.reviews if row.item_id == "R_HOURS_PER_CREDIT")
            review.cites = [malformed, valid + malformed]
            review.added_cites = [f"SCH-IMPL-20250501：第 四 點", f"SCH-IMPL-20250501:{malformed}"]
        return output

    monkeypatch.setattr(fakes, "run_checker", checker)
    path = run_evaluation(output_root=tmp_path, case_ids=["N02"])
    item = next(row for row in _csv(path / "items.csv") if row["mode"] == "checker_no_rule"
                and row["item_id"] == "R_HOURS_PER_CREDIT")
    case = next(row for row in _csv(path / "cases.csv") if row["mode"] == "checker_no_rule")
    assert json.loads(item["actual_cites"]) == json.loads(case["checker_threshold_cites"]) == [valid]
    assert case["checker_threshold_citation_ok"] == "True"
    summary = (path / "summary.md").read_text(encoding="utf-8")
    assert f'查核代理引用：["{valid}"]' in summary and "不含 Gemini 思考 token" in summary
    for name in ("items.csv", "cases.csv", "summary.md"):
        assert malformed not in (path / name).read_text(encoding="utf-8-sig")


def test_discovery_uses_expected_and_new_fixture(tmp_path):
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()
    case = fakes.load_case("N02").model_copy(update={"case_id": "NEW"})
    (fixture_dir / "case_NEW.json").write_text(case.model_dump_json(), encoding="utf-8")
    (fixture_dir / "expected.json").write_text(json.dumps({
        "NEW": {"overall": "FAIL", "items": {"R_HOURS_PER_CREDIT": "FAIL", "R_HOURS_PER_TERM": "PASS"}},
    }), encoding="utf-8")
    result = run_evaluation(fixtures=fixture_dir, output_root=tmp_path / "runs")
    rows = _csv(result / "cases.csv")
    assert len(rows) == 4 and {row["case_id"] for row in rows} == {"NEW"}
    assert next(row for row in rows if row["mode"] == "full")["overall_ok"] == "True"


def test_calibration_counts_labeled_high_results(tmp_path, monkeypatch):
    original_checker = fakes.run_checker

    def checker(view, tools):
        output = original_checker(view, tools)
        return output.model_copy(update={"search_ok": True})

    monkeypatch.setattr(fakes, "run_checker", checker)
    result = run_evaluation(output_root=tmp_path, case_ids=["N02"])
    rows = {row["confidence"]: row for row in _csv(result / "confidence.csv")}
    assert rows["HIGH"] == dict(confidence="HIGH", correct="2", count="2", accuracy="100.0%")
    assert rows["MEDIUM"]["count"] == "0"


@pytest.mark.parametrize(("metadata", "thoughts", "total", "reason", "cap"), [
    ({"thoughts_tokens": 7, "total_tokens": 39, "finish_reason": "STOP", "max_output_tokens": 4096},
     7, 39, "STOP", 4096),
    ({"thoughts_tokens": 0, "total_tokens": 0, "finish_reason": "MAX_TOKENS", "max_output_tokens": 5},
     0, 0, "MAX_TOKENS", 5),
    ({"thoughts_tokens": 3, "total_tokens": None, "finish_reason": None, "max_output_tokens": 4096},
     3, None, None, 4096),
    ({}, None, None, None, None),
])
def test_baseline_invokes_common_llm_once_and_records_tokens(
    monkeypatch, tmp_path, metadata, thoughts, total, reason, cap,
):
    case = fakes.load_case("N02")
    prompts = []
    monkeypatch.setattr(llm, "CALLS", [])
    monkeypatch.setattr(llm, "BACKEND", "aistudio")
    usage = SimpleNamespace(prompt_token_count=25, candidates_token_count=5)
    output = json.dumps([{"item_id": i.item_id, "verdict": "INSUFFICIENT", "cites": []} for i in case.items])

    def model(*, contents, **kwargs):
        prompts.append(contents)
        return SimpleNamespace(text=output, usage_metadata=usage,
                               candidates=[SimpleNamespace(finish_reason=reason)])

    # Feed legacy and partial CALLS entries through the report reader as well.
    record = llm._record

    def record_fixture(kind, n_in, n_out, sec, **kwargs):
        record(kind, n_in, n_out, sec)
        entry = llm.CALLS[-1]
        for key in ("thoughts_tokens", "total_tokens", "finish_reason", "max_output_tokens"):
            entry.pop(key)
        entry.update(metadata)

    monkeypatch.setattr(llm, "_record", record_fixture)
    monkeypatch.setattr(llm, "_client", SimpleNamespace(models=SimpleNamespace(generate_content=model)))
    result = _evaluate(case, "baseline", {"A": fakes}, live=True)
    assert not result.error
    assert len(prompts) == result.llm_attempts == result.llm_calls == 1
    assert (result.input_tokens, result.output_tokens) == (25, 5)
    assert (result.thoughts_tokens, result.provider_total_tokens) == (thoughts, total)
    assert result.finish_reason == [reason]
    assert result.max_output_tokens == [cap]
    write_reports(tmp_path, [result], {"N02": {"items": {}, "overall": "FAIL"}}, live=True)
    row, = _csv(tmp_path / "cases.csv")
    assert row["input_tokens"] == "25"
    assert row["output_tokens"] == "5"
    assert row["input_plus_output_tokens"] == "30"
    assert row["thoughts_tokens"] == ("" if thoughts is None else str(thoughts))
    assert row["provider_total_tokens"] == ("" if total is None else str(total))
    assert json.loads(row["finish_reason"]) == [reason]
    assert json.loads(row["max_output_tokens"]) == [cap]
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert f"| N02 | {thoughts if thoughts is not None else '未知'} | " in summary
    assert f"`{row['finish_reason']}` | `{row['max_output_tokens']}`" in summary
    for item in case.items:
        assert item.item_id in prompts[0]
        assert all(hit.cite in prompts[0] for hit in fakes.regs_search_full(item.question))


@pytest.mark.parametrize(("counts", "expected"), [
    ([0, 0], 0), ([0, 39], 39), ([39, None], None), ([], None),
])
def test_token_total_requires_complete_records(counts, expected):
    assert complete_token_sum(iter(counts)) == expected


def test_budget_blocks_attempt_thirteen_including_failure_and_format_retry(monkeypatch):
    from google.genai import errors
    from langgraph.graph import END, START, StateGraph

    monkeypatch.setattr(llm, "CALLS", [])
    monkeypatch.setattr(llm, "FAILED_ATTEMPTS", [])
    monkeypatch.setattr(llm, "MAX_CALLS", 300)
    monkeypatch.setattr(llm, "BACKEND", "aistudio")
    waits = Mock()
    monkeypatch.setattr(llm.time, "sleep", waits)
    ok = SimpleNamespace(text='{"ok": true}')
    transport = Mock(side_effect=[
        *([ok] * 9), SimpleNamespace(text="invalid JSON"),
        errors.ServerError(504, {"error": {"status": "DEADLINE_EXCEEDED"}}), ok,
    ])
    monkeypatch.setattr(llm, "_client", SimpleNamespace(models=SimpleNamespace(generate_content=transport)))

    def node(state):
        for _ in range(9):
            llm.llm("synthetic")
        assert llm.llm_json("synthetic") == {"ok": True}
        llm.llm("blocked")
        return state

    graph = StateGraph(dict)
    graph.add_node("model", node)
    graph.add_edge(START, "model")
    graph.add_edge("model", END)
    result = Run("N02", "full")
    with _call_budget(12, result), pytest.raises(llm.Budget):
        graph.compile().invoke({})
    assert result.llm_attempts == transport.call_count == 12
    assert len(llm.CALLS) == 11
    assert len(llm.FAILED_ATTEMPTS) == 1
    assert transport.call_args_list[10].kwargs["contents"] == transport.call_args_list[11].kwargs["contents"]
    waits.assert_called_once()
