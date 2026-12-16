"""記錄流程節點的摘要、耗時和模型呼叫數。"""

from functools import wraps
from time import perf_counter, time

from common import llm
from common.contracts import Case, CheckOutput, ExecOutput, FinalReport, LogEntry, ScopeResult


def _summarize(values: dict) -> str:
    parts = []
    for key, value in values.items():
        if isinstance(value, Case):
            summary = f"{value.case_id}，{len(value.items)} 個要件"
        elif isinstance(value, ScopeResult):
            summary = "範圍內" if value.in_scope else "範圍外"
        elif isinstance(value, ExecOutput):
            summary = f"{len(value.claims)} 個判定"
        elif isinstance(value, CheckOutput):
            summary = f"{len(value.reviews)} 個查核"
        elif isinstance(value, FinalReport):
            summary = f"{value.overall.value}，{len(value.human_review_items)} 個要件需覆核"
        elif isinstance(value, (str, list)):
            unit = "字" if isinstance(value, str) else "筆"
            summary = f"{len(value)} {unit}"
        else:
            summary = str(value)
        parts.append(f"{key}={summary}")
    return "、".join(parts)


def log_node(node, tool: str, inputs: tuple[str, ...]):
    """包裝節點，追加一筆 LogEntry。中斷中的節點在完成時才記錄。"""
    @wraps(node)
    def run(state):
        timestamp = time()
        started, calls_before = perf_counter(), len(llm.CALLS)
        update = node(state)
        elapsed, calls = perf_counter() - started, len(llm.CALLS) - calls_before
        note = update.pop("_note", "")
        entry = LogEntry(
            ts=timestamp, node=node.__name__, tool=tool,
            input_summary=_summarize({key: state[key] for key in inputs}),
            output_summary=_summarize(update),
            sec=elapsed, llm_calls=calls, note=note,
        )
        return {**update, "log": [*state["log"], entry]}

    return run
