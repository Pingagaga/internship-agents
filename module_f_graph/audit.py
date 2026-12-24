"""可追溯的執行紀錄：逐步記下誰做了什麼、查了什麼、取回哪些證據。

與 LogEntry 的分工：LogEntry 只留筆數摘要、不含申請內容；這裡的紀錄含申請原文、
代理判定與條文全文，只寫到 runs/（已列入 .gitignore），不要上傳真實個案。
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from functools import wraps
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

from common import llm
from common.contracts import Chunk

SCHEMA_VERSION = 1
# 每一步是誰做的。程式做的事不可記在代理名下。
_ACTORS = {
    "preprocess": "程式（案件前處理，以模型擷取欄位）",
    "executor": "執行代理",
    "checker": "查核代理",
    "adjudicate": "程式（裁決）",
    "human_review": "人工",
}
_TITLES = {
    "preprocess": "擷取案件欄位", "scope": "判斷是否在審查範圍", "resolve": "選出適用規章",
    "conflict": "列出規章衝突", "rules": "計算門檻與檢查附件", "executor": "提出判定",
    "checker": "獨立查核", "adjudicate": "裁決", "human_review": "人工覆核", "finalize": "輸出結果",
}


def _dump(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [_dump(item) for item in value]
    return value


def code_version() -> str:
    """目前程式的 commit；有未提交的修改會註明。查不到時照實寫未知。"""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=Path(__file__).resolve().parents[1], capture_output=True,
                              text=True, encoding="utf-8", timeout=10, check=True).stdout.strip()
    try:
        commit = git("rev-parse", "--short=12", "HEAD")
        return commit + ("（另有未提交的修改）" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.SubprocessError):
        return "未知"


def _fact_checks(replies: list[dict], facts: list[str]) -> list[dict]:
    """取出查核代理逐條核對的回答，照模型原樣記錄；讀不出來的略過，不補寫。"""
    found = []
    for reply in replies:
        if reply["kind"] not in ("查核-判定", "查核-補填"):
            continue
        try:
            reviews = json.loads(re.search(r"\{.*\}", reply["text"], re.S).group(0)).get("reviews") or []
        except (AttributeError, json.JSONDecodeError):
            continue
        for review in reviews if isinstance(reviews, list) else []:
            for fact in (review.get("fact_checks") or []) if isinstance(review, dict) else []:
                if not isinstance(fact, dict):
                    continue
                text = str(fact.get("fact") or "")
                number = re.match(r"\s*F(\d+)", text)
                index = int(number.group(1)) - 1 if number else -1
                found.append({
                    "item_id": review.get("item_id"), "asked_again": reply["kind"] == "查核-補填",
                    "answer": text, "case_fact": facts[index] if 0 <= index < len(facts) else None,
                    "cite": str(fact.get("cite") or ""), "result": str(fact.get("result") or ""),
                })
    return found


class AuditTrail:
    """收集一次執行的所有步驟。每一輪各自成為一步，後一輪不會覆寫前一輪。"""

    def __init__(self, raw_text: str = "", case_id: str | None = None, simulated: str = ""):
        self.started_at = datetime.now(timezone.utc)
        self.raw_text, self.case_id, self.simulated = raw_text, case_id, simulated
        self.steps: list[dict] = []
        self.evidence: dict[str, dict] = {}
        self.final: dict | None = None
        self.error: str = ""
        self._searches: list[dict] = []
        self._replies_from = 0

    # ───── 收集 ─────

    def watch_search(self, search: Callable) -> Callable:
        """包住檢索工具，記下實際送出的查詢與取回的證據；不改變工具的結果或例外。"""
        @wraps(search)
        def run(query: str, *args, **kwargs):
            entry = {"query": query, "evidence_ids": [], "error": ""}
            self._searches.append(entry)
            try:
                hits = search(query, *args, **kwargs)
            except Exception as exc:
                entry["error"] = type(exc).__name__
                raise
            for hit in hits:
                entry["evidence_ids"].append(hit.chunk_id)
                self.evidence.setdefault(hit.chunk_id, Chunk.model_validate(
                    hit.model_dump(include=set(Chunk.model_fields))).model_dump(mode="json"))
            return hits
        return run

    def watch_node(self, node: Callable) -> Callable:
        """包住流程節點，完成或失敗時各記一步。"""
        @wraps(node)
        def run(state):
            self._searches = []
            calls, failed, started = len(llm.CALLS), len(llm.FAILED_ATTEMPTS), perf_counter()
            self._replies_from = len(llm.REPLIES)
            begun = datetime.now(timezone.utc).isoformat()
            step = {
                "seq": len(self.steps) + 1, "node": node.__name__,
                "actor": _ACTORS.get(node.__name__, "程式"), "action": _TITLES.get(node.__name__, node.__name__),
                "round": None, "started_at": begun,
            }
            try:
                update = node(state)
            except Exception as exc:
                step["error"] = type(exc).__name__
                step["searches"] = self._searches
                self._usage(step, calls, failed, started)
                self.steps.append(step)
                raise
            step.update(self._details(node.__name__, state, update))
            self._usage(step, calls, failed, started)
            self.steps.append(step)
            return update
        return run

    @staticmethod
    def _usage(step: dict, calls: int, failed: int, started: float) -> None:
        records = llm.CALLS[calls:]
        totals = [record.get("total_tokens") for record in records]
        step["sec"] = round(perf_counter() - started, 3)
        step["llm"] = {
            "calls": len(records), "failed_attempts": len(llm.FAILED_ATTEMPTS) - failed,
            "input_tokens": sum(record["in"] for record in records),
            "output_tokens": sum(record["out"] for record in records),
            # 供應商沒回報時留 null，不用 0 代替。
            "total_tokens": sum(totals) if totals and None not in totals else (0 if not totals else None),
        }

    def _details(self, node: str, state: dict, update: dict) -> dict:
        if node == "executor":
            output = update["exec_output"]
            return {
                "round": 1,
                "searches": [{**entry, "source": "program"} for entry in self._searches],
                "claims": _dump(output.claims), "conflict_responses": dict(output.conflict_responses),
            }
        if node == "checker":
            output = update["check_output"]
            claims = [{"item_id": claim.item_id, "verdict": claim.verdict.value, "cites": claim.cites}
                      for claim in state["exec_output"].claims]
            return {
                "round": update["round"], "received_claims": claims,
                "received_dispute_cards": _dump(state["dispute_cards"]),
                "searches": self._label_searches(output.queries),
                "reviews": _dump(output.reviews),
                "fact_checks": _fact_checks(
                    llm.REPLIES[self._replies_from:],
                    [fact for fact in state["case"].internship.facts if fact.strip()]),
                "completeness_ok": output.completeness_ok, "search_ok": output.search_ok,
            }
        if node == "adjudicate":
            cards = _dump(update["dispute_cards"])
            again = bool(cards) and state["round"] < 2
            self.final = _dump(update["final"])
            return {
                "round": state["round"], "decisions": self.final["items"], "overall": self.final["overall"],
                "dispute_cards": cards, "note": update["log"][-1].note,
                "next": "開爭點卡，退回查核代理進行第二輪" if again else (
                    "結束；有爭議的要件轉人工" if self.final["human_review_items"] else "結束"),
            }
        if node == "finalize":
            self.final = _dump(state["final"])
            return {"overall": self.final["overall"]}
        return {"output": {key: _dump(value) for key, value in update.items() if key != "log"}}

    def _label_searches(self, reported) -> list[dict]:
        """把 E 回報的要件與來源對到實際查詢；對不上的標為未回報，不猜測。"""
        pending = list(reported)
        labelled = []
        for entry in self._searches:
            match = next((item for item in pending if item.query == entry["query"]), None)
            if match is not None:
                pending.remove(match)
            labelled.append({
                "item_id": match.item_id if match else None,
                "source": match.source if match else "unreported", **entry,
            })
        return labelled

    def fail(self, exc: BaseException) -> None:
        """只記例外類型，避免錯誤訊息帶出金鑰或申請內容。"""
        self.error = type(exc).__name__

    # ───── 輸出 ─────

    def record(self) -> dict:
        usage = [step["llm"] for step in self.steps]
        totals = [item["total_tokens"] for item in usage]
        return {
            "schema_version": SCHEMA_VERSION,
            "simulated": bool(self.simulated), "simulation_scope": self.simulated,
            "case_id": self.case_id or (self.final or {}).get("case_id"),
            "started_at": self.started_at.isoformat(),
            "model": "模擬回應，未呼叫模型" if self.simulated else f"{llm.BACKEND}:{llm.MODEL_ID}",
            "code_version": code_version(),
            "status": f"中途失敗：{self.error}" if self.error else "完成",
            "input": self.raw_text,
            "steps": self.steps,
            "final": None if self.error else self.final,
            "totals": {
                "sec": round(sum(step["sec"] for step in self.steps), 3),
                "llm_calls": sum(item["calls"] for item in usage),
                "failed_attempts": sum(item["failed_attempts"] for item in usage),
                "input_tokens": sum(item["input_tokens"] for item in usage),
                "output_tokens": sum(item["output_tokens"] for item in usage),
                "total_tokens": None if None in totals else sum(totals),
            },
            "evidence": self.evidence,
        }

    def save(self, root: Path) -> Path:
        """寫出 JSON 與由它轉成的 Markdown，回傳 JSON 路徑。每次執行用新檔名，不覆寫。"""
        record = self.record()
        label = re.sub(r"[^\w-]", "_", str(record["case_id"] or "案件"))
        stamp = self.started_at.strftime("%Y%m%dT%H%M%S_%fZ")
        folder = root / "audit"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{'模擬_' if self.simulated else ''}執行紀錄_{label}_{stamp}.json"
        with path.open("x", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False, indent=2)
        path.with_suffix(".md").write_text(to_markdown(record), encoding="utf-8")
        return path


_SOURCES = {"llm": "查核代理自行產生", "program": "程式產生", "unreported": "來源未回報"}


def _cell(value) -> str:
    return str(value).replace("|", "｜").replace("\n", " ")


def _tokens(usage: dict, simulated: bool) -> str:
    if simulated:
        return "無（模擬）"
    total = usage["total_tokens"]
    return f"輸入 {usage['input_tokens']}、輸出 {usage['output_tokens']}、總計 {'未回報' if total is None else total}"


def to_markdown(record: dict) -> str:
    """把 JSON 紀錄轉成可讀的 Markdown，內容只來自紀錄本身。"""
    lines = [f"# 執行紀錄　{record['case_id'] or ''}", ""]
    if record["simulated"]:
        lines += [f"> **模擬執行，不是模型的真實判定。** 模擬範圍：{record['simulation_scope']}", ""]
    totals = record["totals"]
    lines += [
        f"- 狀態：{record['status']}", f"- 開始時間（UTC）：{record['started_at']}", f"- 模型：{record['model']}",
        f"- 程式版本：{record['code_version']}",
        f"- 合計：{totals['sec']} 秒；模型呼叫 {totals['llm_calls']} 次，失敗請求 {totals['failed_attempts']} 次；"
        f"token {_tokens(totals, record['simulated'])}",
        "", "## 輸入", "", record["input"], "", "## 步驟", "",
    ]
    for step in record["steps"]:
        turn = f"（第 {step['round']} 輪）" if step["round"] else ""
        lines += [f"### {step['seq']}. {step['actor']}：{step['action']}{turn}", "",
                  f"{step['sec']} 秒；模型呼叫 {step['llm']['calls']} 次；token {_tokens(step['llm'], record['simulated'])}", ""]
        if step.get("error"):
            lines += [f"**失敗：{step['error']}**", ""]
        if step.get("searches"):
            lines += ["| 要件 | 查詢原文 | 來源 | 取回的證據 id |", "| --- | --- | --- | --- |"]
            lines += [
                f"| {search.get('item_id') or '—'} | {_cell(search['query'])} | "
                f"{_SOURCES.get(search.get('source'), '來源未回報')} | "
                f"{search['error'] or '、'.join(search['evidence_ids']) or '無'} |" for search in step["searches"]
            ] + [""]
        if step.get("claims"):
            lines += ["| 要件 | 判定 | 條號 | 理由 |", "| --- | --- | --- | --- |"]
            lines += [f"| {claim['item_id']} | {claim['verdict']} | {'、'.join(claim['cites'])} | "
                      f"{_cell(claim['reasoning'])} |" for claim in step["claims"]] + [""]
        if step.get("reviews"):
            lines += ["| 要件 | 同意 | 查核判定 | 條號 | 理由 |", "| --- | --- | --- | --- | --- |"]
            lines += [f"| {review['item_id']} | {'同意' if review['agrees'] else '**不同意**'} | {review['verdict']} | "
                      f"{'、'.join(review['cites'])} | {_cell(review['feedback'])} |" for review in step["reviews"]] + [""]
        # 「無關」留在 JSON，這裡只列有判斷的，方便閱讀。
        judged = [fact for fact in step.get("fact_checks") or [] if fact["result"] != "無關"]
        if judged:
            lines += ["逐條核對案件事實（判為「無關」的只列在 JSON）：", "",
                      "| 要件 | 案件事實 | 結果 | 條號 |", "| --- | --- | --- | --- |"]
            lines += [f"| {fact['item_id']} | {_cell(fact['case_fact'] or fact['answer'])} | {fact['result']} | "
                      f"{_cell(fact['cite'])} |" for fact in judged] + [""]
        if step.get("dispute_cards"):
            lines += ["爭點卡："] + [
                f"- {card['item_id']}：執行 {card['exec_verdict']}，查核 {card['check_verdict']}，"
                f"不一致類型 {card['diff_type']}" for card in step["dispute_cards"]] + [""]
        if step.get("next"):
            lines += [f"下一步：{step['next']}", ""]
    if record["final"]:
        lines += ["## 最後結論", "", f"整件（初步判定）：**{record['final']['overall']}**", "",
                  "| 要件 | 判定 | 信心 | 依據 | 理由 |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {item['item_id']} | {item['verdict']} | {item['confidence']} | {'、'.join(item['cites'])} | "
                  f"{_cell(item['reason'])} |" for item in record["final"]["items"]] + [""]
    lines += ["## 證據", "", "開啟條文原文：`python -m module_f_graph.demo --evidence <證據 id>`", "",
              "| 證據 id | 條號 | 文件 |", "| --- | --- | --- |"]
    lines += [f"| {key} | {item['cite']} | {_cell(item['doc_name'])} |" for key, item in record["evidence"].items()]
    return "\n".join(lines) + "\n"
