"""Demo 入口：執行一案、存下執行紀錄，或用證據 id 開啟條文原文。

    python -m module_f_graph.demo                       正式執行（需要 GOOGLE_API_KEY）
    python -m module_f_graph.demo --simulate            離線模擬，只示範流程與紀錄格式
    python -m module_f_graph.demo --evidence <證據 id>   列出條文全文與原始檔位置
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from common import llm

from .graph import review_case_recorded

ROOT = Path(__file__).resolve().parents[1]
CASES = Path(__file__).resolve().parent / "demo_cases"
DEFAULT_CASE = "D07"
SIMULATED_CASE = "D02"        # 離線腳本只準備了這一案
SIMULATION_SCOPE = "所有模型回應都是預先寫好的腳本，檢索以關鍵字比對代替向量模型；其餘為正式程式"

_ORG = "R_ORG_QUALIFICATION"
_ORG_LAW = "MOE-LAW-COOP-20250623:第6-2條第1項"
_EXTRACTED = {
    "student": {"dept": "資訊管理學系", "program": "學士", "grade": 4, "admission_year": None, "is_foreign": None},
    "internship": {
        "course_type": "domestic", "academic_year": 115, "semester": "下", "credits": 4, "hours": 300,
        "weeks": None, "days_per_week": 3.5, "hours_per_day": None, "hours_per_week": None,
        "org_name": "某製造公司（虛構）", "employment": "unknown", "job_description": "系統維運實習",
        "facts": ["實習場所在 18 個月前發生重大職業災害", "公司主張雇主沒有過失，調查報告尚待核驗",
                  "學校尚未查明事故原因，也還沒完成現場安全評估"],
    },
    "attachments": ["INTERN_PLAN", "CONTRACT", "INSURANCE_PROOF"],
}


def _scripted_reply(prompt: str, kind: str) -> dict:
    """離線腳本。只有機構資格一項安排成兩邊不一致，其餘照抄執行代理或規則的結果。"""
    if kind.startswith("C.case_extract"):
        return _EXTRACTED
    items = list(dict.fromkeys(re.findall(r"\bR_[A-Z_]+\b", prompt)))
    cites = list(dict.fromkeys(re.findall(r'cite="?([A-Z][A-Z0-9-]+:[^\s"|]+)', prompt)))
    if kind.startswith("L3a.executor"):
        claims = []
        for item in items:
            wanted = [_ORG_LAW] if item == _ORG else ["SCH-IMPL-20260423:第", "MOE-LAW-COOP-20250623:第"]
            cite = next((cite for want in wanted for cite in cites if cite.startswith(want)), cites[0])
            claims.append({
                "item_id": item, "verdict": "DISPUTED" if item == "R_INSURANCE" else "PASS", "cites": [cite],
                "key_facts": [], "reasoning": "〔模擬〕公司主張無過失，視為符合機構條件" if item == _ORG else "〔模擬〕",
            })
        return {"claims": claims, "conflict_responses": {}}
    if kind == "查核-查詢":
        special = ["合作機構 最近二年 重大職業災害 雇主證明無過失", "實習機構 重大職災 重新評估 適切性 安全"]
        return {"queries": {item: special if item == _ORG else [f"〔模擬〕{item} 上位規定", f"〔模擬〕{item} 例外 適用對象"]
                            for item in items}}
    if kind == "查核-判定":
        reviews = []
        for item, verdict in re.findall(r"- (R_[A-Z_]+)（[A-Z_]+）：.*?｜執行代理判定：([A-Z]+)", prompt):
            org = item == _ORG
            reviews.append({
                "item_id": item, "agrees": not org, "verdict": "INSUFFICIENT" if org else verdict,
                "cites": [_ORG_LAW] if org else [], "error_type": "FACT_MISREAD" if org else "NONE", "added_cites": [],
                "feedback": "〔模擬〕無過失須由雇主證明，調查報告尚待核驗，現有證據不足以判符合" if org else "〔模擬〕同意",
            })
        return {"reviews": reviews}
    raise ValueError(f"離線腳本沒有準備這種呼叫：{kind}")


def _keyword_search(query, indices, k):
    from common.contracts import SearchHit
    from module_a_corpus import retriever

    chunks = retriever.load_chunks()
    text = re.sub(r"\s+", "", query)
    grams = {text[i:i + 2] for i in range(len(text) - 1)}
    scores = {i: sum(gram in chunks[i].text for gram in grams) for i in indices}
    ranked = sorted(indices, key=lambda i: -scores[i])[:k]
    return [SearchHit(**chunks[i].model_dump(), rank=rank, score=scores[i] / max(len(grams), 1))
            for rank, i in enumerate(ranked, 1)]


@contextmanager
def simulated_services():
    """暫時換掉模型請求與向量檢索，離開時一定還原。"""
    from module_a_corpus import retriever

    def generate(prompt, kind, cfg):
        llm._begin_attempt()
        return SimpleNamespace(text=json.dumps(_scripted_reply(prompt, kind), ensure_ascii=False))

    replaced = [(llm, "BACKEND", "aistudio"), (llm, "_init", lambda: None), (llm, "_generate", generate),
                (retriever, "_search_indices", _keyword_search)]
    originals = [(target, name, getattr(target, name)) for target, name, _ in replaced]
    try:
        for target, name, value in replaced:
            setattr(target, name, value)
        yield
    finally:
        for target, name, value in originals:
            setattr(target, name, value)


def show_evidence(chunk_id: str) -> str:
    """依證據 id 回傳條文全文、效力狀態與原始檔位置。"""
    from module_a_corpus import retriever

    chunk = next((chunk for chunk in retriever.load_chunks() if chunk.chunk_id == chunk_id), None)
    if chunk is None:
        raise ValueError(f"規章庫沒有這個證據 id：{chunk_id}")
    document = next(doc for doc in retriever.load_documents() if doc.doc_id == chunk.doc_id)
    source = next((ROOT / "data" / "raw").rglob(document.source_file), None)
    return "\n".join([
        f"證據 id：{chunk.chunk_id}", f"條號：{chunk.cite}",
        f"文件：{chunk.doc_name}（{chunk.level.value}，{chunk.date}，效力 {chunk.status.value}）",
        f"原始檔：{source.relative_to(ROOT) if source else document.source_file + '（找不到檔案）'}"
        + (f"，第 {chunk.page} 頁" if chunk.page else ""),
        f"解析文字：data/text/{chunk.doc_id}.txt", "", chunk.text,
    ])


def main(argv: list[str] | None = None) -> int:
    """執行命令列，成功回傳 0。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--simulate", action="store_true", help="離線模擬，不呼叫模型")
    parser.add_argument("--evidence", metavar="ID", help="開啟一筆證據的條文原文")
    parser.add_argument("--case", help=f"demo_cases/ 內的案例名稱，或純文字檔路徑；預設 {DEFAULT_CASE}（離線模擬固定 {SIMULATED_CASE}）")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    args.case = args.case or (SIMULATED_CASE if args.simulate else DEFAULT_CASE)
    if args.evidence:
        try:
            print(show_evidence(args.evidence))
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        return 0
    if args.simulate and args.case != SIMULATED_CASE:
        parser.error(f"離線腳本只準備了 {SIMULATED_CASE}；其他案例請正式執行")
    if not args.simulate and llm.BACKEND == "aistudio":
        try:
            llm._get_key()
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
    built_in = CASES / f"{args.case}.txt"
    path = built_in if built_in.is_file() else Path(args.case)
    if not path.is_file():
        parser.error(f"找不到案例：{args.case}")
    text = path.read_text(encoding="utf-8").strip()

    print("離線模擬執行（判定是寫好的腳本）" if args.simulate else f"正式執行，案例 {path.stem}，模型 {llm.MODEL_ID}")
    try:
        if args.simulate:
            with simulated_services():
                result = review_case_recorded(text, path.stem, output_root=args.output_root, simulated=SIMULATION_SCOPE)
        else:
            result = review_case_recorded(text, path.stem, output_root=args.output_root)
    except Exception as exc:
        print(f"執行失敗：{type(exc).__name__}。已完成的步驟存在 {args.output_root / 'audit'}", file=sys.stderr)
        return 1
    report, log, saved = result
    rounds = sum(entry.node == "checker" for entry in log)
    print(f"整件（初步判定）：{report.overall.value}；查核 {rounds} 輪")
    for item in report.items:
        print(f"  {item.item_id}：{item.verdict.value}／{item.confidence.value}　{item.reason}")
    record = json.loads(saved.read_text(encoding="utf-8"))
    if any(step["llm"]["calls"] < 2 for step in record["steps"] if step["node"] == "checker"):
        print("注意：查核代理的模型呼叫沒有完成，這次等於沒有獨立查核，結果不算數，請稍後再跑。")
    elif rounds < 2:
        print("注意：這次沒有進入第二輪，不能當作「退回重做」的 Demo 紀錄。")
    print(f"執行紀錄：{saved}\n　　　　　{saved.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
