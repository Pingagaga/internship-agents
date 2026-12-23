"""比對基準答案並輸出評測報表。"""

from collections.abc import Iterable
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

from common.contracts import Confidence

if TYPE_CHECKING:
    from .run_eval import Run


def _value(value):
    return value.value if value is not None else ""


def _json_list(values):
    return json.dumps(values, ensure_ascii=False)


def complete_token_sum(values: Iterable[int | None]) -> int | None:
    """只有每筆呼叫都有用量且至少有一筆時，才回報總和。"""
    total = None
    for value in values:
        if value is None:
            return None
        total = value if total is None else total + value
    return total


def _token_label(value: int | None) -> str:
    return "未知" if value is None else str(value)


def _usage_fields(run: "Run") -> dict:
    return dict(
        llm_attempts=run.llm_attempts, llm_calls=run.llm_calls,
        failed_attempts=_json_list(run.failed_attempts), input_tokens=run.input_tokens,
        output_tokens=run.output_tokens, input_plus_output_tokens=run.input_tokens + run.output_tokens,
        thoughts_tokens=run.thoughts_tokens, provider_total_tokens=run.provider_total_tokens,
        finish_reason=_json_list(run.finish_reason), max_output_tokens=_json_list(run.max_output_tokens),
    )


def _rows(run: "Run", expected: dict) -> tuple[list[dict], dict]:
    item_rows = []
    required = expected.get("must_cite_any", {})
    labels = expected["items"]
    for item_id in dict.fromkeys([*labels, *required, *(run.input_item_ids or []), *run.predictions]):
        prediction = run.predictions.get(item_id)
        needs_cites = required.get(item_id, [])
        actual_cites = prediction.cites if prediction else []
        actual_verdict = _value(prediction.verdict) if prediction else ""
        expected_verdict = labels.get(item_id, "")
        verdict_ok = actual_verdict == expected_verdict if expected_verdict else None
        citation_ok = bool(set(needs_cites) & set(actual_cites)) if needs_cites else None
        item_rows.append(dict(
            mode=run.mode, case_id=run.case_id, item_id=item_id,
            expected_verdict=expected_verdict, actual_verdict=actual_verdict, verdict_ok=verdict_ok,
            must_cite_any=_json_list(needs_cites), actual_cites=_json_list(actual_cites),
            citation_ok=citation_ok, correct=verdict_ok and citation_ok is not False if expected_verdict else None,
            confidence=_value(prediction.confidence) if prediction else "",
        ))
    expected_threshold = required.get("R_HOURS_PER_CREDIT", [])
    threshold = run.predictions.get("R_HOURS_PER_CREDIT")
    checker_threshold_cites = threshold.cites if threshold and run.checker_threshold is not None else []
    overall = _value(run.overall)
    overall_comparable = run.input_item_ids is None or set(run.input_item_ids) == set(labels)
    return item_rows, dict(
        mode=run.mode, case_id=run.case_id, expected_overall=expected["overall"],
        actual_overall=overall, overall_comparable=overall_comparable,
        overall_ok=(not run.error and overall == expected["overall"]) if overall_comparable else None,
        input_item_ids=_json_list(run.input_item_ids),
        correct_items=sum(row["correct"] is True for row in item_rows), expected_items=len(labels),
        extra_items=sum(row["item_id"] in run.predictions and not row["expected_verdict"] for row in item_rows),
        **_usage_fields(run),
        simulated_calls=run.simulated_calls, seconds=round(run.seconds, 4),
        checker_search_ok=run.checker_search_ok,
        executor_hours_per_credit=_value(run.executor_threshold),
        checker_hours_per_credit=_value(run.checker_threshold),
        checker_threshold_cites=_json_list(checker_threshold_cites),
        checker_threshold_citation_ok=(
            bool(set(checker_threshold_cites) & set(expected_threshold))
            if run.checker_threshold is not None and expected_threshold else None
        ),
        nodes=" > ".join(run.nodes), error=run.error,
    )


def _write_csv(path: Path, rows: list[dict], columns=()) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys() if rows else columns)
        writer.writeheader()
        writer.writerows(rows)


def _rate(correct: int, total: int) -> str:
    return f"{correct / total:.1%}" if total else "—"


def write_reports(
    path: Path, runs: list["Run"], expected: dict, *, live: bool, preprocessing: Iterable["Run"] = (),
) -> None:
    """輸出逐要件、案例、信心校準與 Markdown 摘要。"""
    items, cases = [], []
    for run in runs:
        item_rows, case_row = _rows(run, expected[run.case_id])
        items.extend(item_rows)
        cases.append(case_row)
    _write_csv(path / "items.csv", items, (
        "mode", "case_id", "item_id", "expected_verdict", "actual_verdict", "verdict_ok",
        "must_cite_any", "actual_cites", "citation_ok", "correct", "confidence",
    ))
    _write_csv(path / "cases.csv", cases)
    if live:
        _write_csv(path / "preprocessing.csv", [
            dict(case_id=run.case_id, input_item_ids=_json_list(run.input_item_ids),
                 seconds=round(run.seconds, 4), error=run.error, **_usage_fields(run))
            for run in preprocessing
        ])

    calibration = []
    for confidence in (Confidence.HIGH, Confidence.MEDIUM):
        labeled = [row for row in items if row["confidence"] == confidence.value and row["correct"] is not None]
        correct = sum(row["correct"] for row in labeled)
        calibration.append(dict(confidence=confidence.value, correct=correct, count=len(labeled),
                                accuracy=_rate(correct, len(labeled))))
    _write_csv(path / "confidence.csv", calibration)

    lines = [
        "# F 模組評測摘要", "",
        "正式評測：每案共用一次 C 擷取。前處理用量另列於 preprocessing.csv，"
        "並從各模式的 12 次案件預算保留同等額度。" if live else
        "執行環境：全 Fake。基準組使用一次模擬回應驗證報表，正式模型呼叫為零。",
        "",
        "要件正確須同時符合預期 verdict 與必備引用（若有）。額外要件列於 CSV，"
        "不列入正確率分母。未產出預期要件視為不符。信心校準只採有信心欄位的已標註要件。"
        "輸入要件與標註不一致時，保留實際 overall，但不計入案件整體正確率。",
        "",
        "輸入＋候選輸出沿用原紀錄，不含 Gemini 思考 token。思考與供應商總 Token 分別取自 Gemini 回報的欄位，"
        "有缺值或沒有成功呼叫時顯示未知（CSV 留空）。0 代表已知零用量。",
        "",
        "| 模式 | 案件整體正確 | 要件正確 | LLM 嘗試／成功 | 輸入＋候選輸出 Token | 思考 Token | 供應商總 Token | 耗時（秒） | 有錯誤案件 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in dict.fromkeys(row["mode"] for row in cases):
        rows = [row for row in cases if row["mode"] == mode]
        comparable = [row for row in rows if row["overall_ok"] is not None]
        called = [row for row in rows if row["llm_calls"]]
        overall_score = (f"{sum(row['overall_ok'] for row in comparable)}/{len(comparable)}"
                         if comparable else "—")
        thoughts = complete_token_sum(row["thoughts_tokens"] for row in called)
        provider_total = complete_token_sum(row["provider_total_tokens"] for row in called)
        lines.append(
            f"| {mode} | {overall_score} | "
            f"{sum(row['correct_items'] for row in rows)}/{sum(row['expected_items'] for row in rows)} | "
            f"{sum(row['llm_attempts'] for row in rows)}/{sum(row['llm_calls'] for row in rows)} | "
            f"{sum(row['input_plus_output_tokens'] for row in rows)} | "
            f"{_token_label(thoughts)} | {_token_label(provider_total)} | "
            f"{sum(row['seconds'] for row in rows):.3f} | "
            f"{sum(bool(row['error']) for row in rows)} |"
        )
    if any(row["llm_calls"] for row in cases):
        lines += [
            "", "## LLM 停止診斷", "",
            "陣列依成功呼叫順序排列，null 代表未知。MAX_TOKENS 表示模型達到輸出上限。",
            "",
            "| 模式 | 案件 | 思考 Token | 供應商總 Token | finish_reason | max_output_tokens |",
            "| --- | --- | ---: | ---: | --- | --- |",
        ]
        for row in cases:
            if row["llm_calls"]:
                lines.append(
                    f"| {row['mode']} | {row['case_id']} | {_token_label(row['thoughts_tokens'])} | "
                    f"{_token_label(row['provider_total_tokens'])} | "
                    f"`{row['finish_reason']}` | `{row['max_output_tokens']}` |"
                )
    lines += ["", "## 信心校準", "", "| 信心 | 正確數 | 樣本數 | 正確率 |", "| --- | ---: | ---: | ---: |"]
    for row in calibration:
        lines.append(f"| {row['confidence']} | {row['correct']} | {row['count']} | {row['accuracy']} |")
    probes = [row for row in cases if row["mode"] == "checker_no_rule"]
    if probes:
        probe = probes[0]
        lines += ["", "## N02 關閉 rule_check", ""]
        if probe["error"] == "AblationPromptContractRequired":
            lines += ["正式消融暫停。D 的查詢同義詞仍含門檻答案，需先完成中性提示配套。"]
        else:
            lines += [
                f"- 執行代理每學分時數判定：{probe['executor_hours_per_credit'] or '未產出'}",
                f"- 查核代理每學分時數判定：{probe['checker_hours_per_credit'] or '未產出'}",
                f"- 查核代理引用：{probe['checker_threshold_cites']}",
                "- 用同一案件的 checker 模式比較開啟規則時的判定與引用。"
                "確認獨立查核時，查核代理需同時判對門檻並引用預期條號。",
            ]
    lines += ["", "逐要件、案件與信心表分別見 items.csv、cases.csv、confidence.csv。", ""]
    (path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
