"""F：LangGraph 主流程（公開介面）。"""
from functools import cache
from pathlib import Path
from threading import RLock
from typing import TypedDict
from uuid import uuid4

import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from common import llm
from common.contracts import (
    Case, CheckOutput, CheckView, ClaimSummary, Conflict,
    DisputeCard, ExecOutput, ExecView, FinalReport,
    LogEntry, RuleCheckResult, ScopeResult,
)

from .adjudicate import adjudicate as adjudicate_items
from .audit import AuditTrail
from .citations import clean_cites
from .execution_log import log_node
from .loader import load_modules


_RUN_LOCK = RLock()
CALL_LIMIT = 12


class _State(TypedDict, total=False):
    raw_text: str
    case: Case
    scope: ScopeResult
    applicable_doc_ids: list[str]
    excluded_docs: list[dict]
    conflicts: list[Conflict]
    rule_results: list[RuleCheckResult]
    exec_output: ExecOutput
    exec_snippet_ids: list[str]
    check_output: CheckOutput
    check_snippet_ids: list[str]
    dispute_cards: list[DisputeCard]
    round: int
    final: FinalReport
    log: list[LogEntry]


_NEUTRAL_QUESTIONS = {
    "R_HOURS_PER_CREDIT": "每學分實習時數應符合哪些規定？",
    "R_HOURS_PER_TERM": "單學期實習總時數應符合哪些規定？",
}


def _neutral_agent_case(case: Case) -> Case:
    """只傳結構化案件事實，避免原文、擷取敘述或題目預先提供法規答案。"""
    neutral = case.model_copy(deep=True)
    neutral.raw_text = ""
    # N02 只需要已知系所身分；不傳模型擷取的任意文字。
    if neutral.student.dept != "資訊管理學系":
        neutral.student.dept = ""
    internship = neutral.internship
    internship.org_name = ""
    internship.job_description = ""
    internship.facts = [
        f"{name} {value:g} {unit}"
        for name, value, unit in (
            ("申請學分", internship.credits, "學分"),
            ("實習總時數", internship.hours, "小時"),
        )
        if value is not None
    ]
    for item in neutral.items:
        item.question = _NEUTRAL_QUESTIONS.get(item.item_id, "本要件應符合哪些規定？")
    return neutral


def _shared_view(state: _State, *, rule_check_enabled: bool) -> dict:
    return {
        "case": state["case"] if rule_check_enabled else _neutral_agent_case(state["case"]),
        "applicable_doc_ids": state["applicable_doc_ids"],
        # 衝突摘要與規則公式可包含門檻，消融組須自行檢索原文。
        "conflicts": state["conflicts"] if rule_check_enabled else [],
        "rule_results": state["rule_results"] if rule_check_enabled else [],
    }


def _select(values: dict, allowed: list[str]) -> dict:
    return {name: values[name] for name in allowed}


def review_case(raw_text: str, case_id: str | None = None, use_fakes: set[str] | None = None) -> tuple[FinalReport, list]:
    """以無暫停模式執行審查，回傳初步報告及逐節點 LogEntry。"""
    graph = _build_graph(case_id, use_fakes, interactive=False)
    with _RUN_LOCK, llm.attempt_budget(llm.AttemptBudget(CALL_LIMIT)):
        state = graph.invoke(_initial_state(raw_text))
    return state["final"], state["log"]


def review_case_recorded(
    raw_text: str, case_id: str | None = None, use_fakes: set[str] | None = None, *,
    output_root: Path | None = None, simulated: str = "",
) -> tuple[FinalReport, list[LogEntry], Path]:
    """執行審查並自動存下可追溯紀錄（JSON 與 Markdown），回傳報告、日誌與 JSON 路徑。

    中途失敗也會存下已完成的步驟，再把原本的例外往外丟。
    simulated 非空時，紀錄會標明是模擬執行及模擬的範圍。
    """
    if use_fakes and not simulated:
        simulated = f"假模組：{'、'.join(sorted(use_fakes))}"
    audit = AuditTrail(raw_text=raw_text, case_id=case_id, simulated=simulated)
    root = output_root or Path(__file__).resolve().parents[1] / "runs"
    try:
        graph = _build_graph(case_id, use_fakes, interactive=False, audit=audit)
        with _RUN_LOCK, llm.attempt_budget(llm.AttemptBudget(CALL_LIMIT)):
            state = graph.invoke(_initial_state(raw_text))
    except BaseException as exc:
        audit.fail(exc)
        audit.save(root)
        raise
    return state["final"], state["log"], audit.save(root)


def _initial_state(raw_text: str) -> _State:
    return {"raw_text": raw_text, "round": 1, "dispute_cards": [], "log": []}


class InteractiveReview:
    """執行單一案件的互動審查，暫停時保留程序內的執行狀態。"""

    def __init__(self, raw_text: str, case_id: str | None = None, use_fakes: set[str] | None = None):
        self._initial = _initial_state(raw_text)
        self._graph = _build_graph(case_id, use_fakes, interactive=True)
        self._config = {"configurable": {"thread_id": str(uuid4())}}
        self._started = self._paused = False
        self._budget = llm.AttemptBudget(CALL_LIMIT)

    def start(self) -> dict | tuple[FinalReport, list[LogEntry]]:
        """開始審查，回傳待人工覆核的資料或已完成的報告與紀錄。"""
        with _RUN_LOCK, llm.attempt_budget(self._budget):
            if self._started:
                raise RuntimeError("本案已開始審查")
            self._started = True
            state = self._graph.invoke(self._initial, config=self._config)
            pauses = state.get("__interrupt__", ())
            self._paused = bool(pauses)
            if self._paused:
                return pauses[0].value
            return state["final"], state["log"]

    def resume(self) -> tuple[FinalReport, list[LogEntry]]:
        """人工確認收到待覆核事項後恢復流程，回傳初步報告與紀錄。"""
        with _RUN_LOCK, llm.attempt_budget(self._budget):
            if not self._paused:
                raise RuntimeError("本案未暫停待人工覆核")
            state = self._graph.invoke(Command(resume=True), config=self._config)
            self._paused = False
            return state["final"], state["log"]


def _build_graph(case_id, use_fakes, *, interactive: bool, stop_after=None, rule_check_enabled=True,
                 fixture_case: Case | None = None, audit: AuditTrail | None = None):
    audit = audit or AuditTrail()
    modules = load_modules(use_fakes)
    a, b, c, d, e = (modules[code] for code in "ABCDE")
    config_path = Path(__file__).resolve().parents[1] / "config" / "agents.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    @cache
    def load_documents():
        return a.load_documents()

    @cache
    def document_ids():
        return {document.doc_id for document in load_documents()}

    def preprocess(state):
        if fixture_case is not None:
            return {"case": fixture_case.model_copy(deep=True)}
        return {"case": c.case_extract(state["raw_text"], case_id)}

    def scope(state):
        return {"scope": c.scope_check(state["case"])}

    def resolve(state):
        result = b.rule_resolve(state["case"])
        return {"applicable_doc_ids": result.applicable_doc_ids, "excluded_docs": result.excluded}

    def conflict(state):
        return {"conflicts": b.rule_conflict(state["case"], state["applicable_doc_ids"])}

    def rules(state):
        if not rule_check_enabled:
            return {"rule_results": []}
        return {"rule_results": [b.rule_check(state["case"], item.item_id) for item in state["case"].items]}

    def agent_tools(available, policy):
        names = policy["tools"]
        if not rule_check_enabled:
            names = [name for name in names if name != "rule_check"]
        return _select(available, names)

    def executor(state):
        policy = config["executor"]
        data = _shared_view(state, rule_check_enabled=rule_check_enabled)
        view = ExecView.model_validate(_select(data, policy["sees"])).model_copy(deep=True)
        applicable_doc_ids = tuple(state["applicable_doc_ids"])

        def regs_search(query: str, k: int = 5):
            return a.regs_search(query, doc_ids=list(applicable_doc_ids), k=k)

        available = {
            "regs_search": audit.watch_search(regs_search),
            "rule_check": b.rule_check,
        }
        output = d.run_executor(view, agent_tools(available, policy))
        return {"exec_output": output, "exec_snippet_ids": output.snippet_ids}

    def checker(state):
        policy = config["checker"]
        data = _shared_view(state, rule_check_enabled=rule_check_enabled)
        data.update(
            exec_claims=[
                ClaimSummary(
                    item_id=claim.item_id, verdict=claim.verdict,
                    cites=clean_cites(claim.cites, document_ids())[0],
                )
                for claim in state["exec_output"].claims
            ],
            dispute_cards=state["dispute_cards"],
            round=2 if state["dispute_cards"] else state["round"],
        )
        view = CheckView.model_validate(_select(data, policy["sees"])).model_copy(deep=True)
        available = {
            "regs_search_full": audit.watch_search(a.regs_search_full),
            "rule_check": b.rule_check,
            "citation_verify": b.citation_verify,
        }
        output = e.run_checker(view, agent_tools(available, policy))
        return {"check_output": output, "check_snippet_ids": output.snippet_ids, "round": view.round}

    def adjudicate(state):
        report, cards, note = adjudicate_items(state, b.rule_precedence, b.citation_verify, load_documents)
        return {"final": report, "dispute_cards": cards, "_note": note}

    def finalize(state):
        return {"final": state["final"]}

    def human_review(state):
        report = state["final"]
        reasons = {item.item_id: item.reason for item in report.items if item.item_id in report.human_review_items}
        interrupt({"case_id": report.case_id, "human_review_items": reasons})
        return {"_note": "人工已確認收到覆核事項：" + "、".join(reasons)}

    def after_adjudicate(state):
        if state["round"] < 2 and state["dispute_cards"]:
            return "checker"
        if interactive and state["final"].human_review_items:
            return "human_review"
        return "finalize"

    graph = StateGraph(_State)
    steps = (
        (preprocess, "case_extract", ("raw_text",)),
        (scope, "scope_check", ("case",)),
        (resolve, "rule_resolve", ("case",)),
        (conflict, "rule_conflict", ("case", "applicable_doc_ids")),
        (rules, "rule_check" if rule_check_enabled else "", ("case",)),
        (executor, "run_executor", ("case", "applicable_doc_ids", "conflicts", "rule_results")),
        (checker, "run_checker", ("case", "exec_output", "dispute_cards")),
        (adjudicate, "rule_precedence、citation_verify", ("round", "exec_output", "check_output")),
    )
    previous = START
    for node, tool, inputs in steps:
        graph.add_node(node.__name__, audit.watch_node(log_node(node, tool, inputs)))
        graph.add_edge(previous, node.__name__)
        previous = node.__name__
        if previous == stop_after:
            graph.add_edge(previous, END)
            return graph.compile()
    destinations = {"checker": "checker", "finalize": "finalize"}
    if interactive:
        graph.add_node("human_review", audit.watch_node(log_node(human_review, "interrupt", ("final",))))
        graph.add_edge("human_review", "finalize")
        destinations["human_review"] = "human_review"
    graph.add_node("finalize", audit.watch_node(log_node(finalize, "", ("final",))))
    graph.add_conditional_edges("adjudicate", after_adjudicate, destinations)
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=InMemorySaver() if interactive else None)
