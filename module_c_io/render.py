"""C：輸出呈現（公開介面，簽名不可改）。"""
import html
import re
from common.contracts import Case, FinalReport, ITEM_CATALOG
from common.textnorm import parse_cite
from module_a_corpus import retriever
from stubs import fakes


VERDICTS = {"PASS": "符合", "FAIL": "不符合", "INSUFFICIENT": "證據不足（待補件）", "DISPUTED": "有爭議（需人工確認）"}
CONFIDENCES = {"HIGH": "高", "MEDIUM": "中", "LOW": "低"}
DOCS = {"CONTRACT": "實習合約", "INSURANCE_PROOF": "投保證明", "INTERN_PLAN": "實習計畫", "ORG_APPLICATION": "廠商申請表", "PARENT_CONSENT": "家長同意書", "OTHER": "其他文件"}
DIFFS = {"ARTICLE": "引用條號不同", "VERSION": "引用版本不同", "VALUE": "數值不同", "FACT": "事實解讀不同"}
EMPLOYMENT = {"employment": "僱傭型", "non_employment": "非僱傭型", "unknown": "未提供／待確認"}


def _text(value):
    """處理 Markdown 特殊字元，避免表格因原文的換行或直線而破版。"""
    if value is None or value == "":
        return "未提供"
    text = str(value)
    # 報告不自行宣告規章效力；保留原始資料於 FinalReport，呈現時標示需確認。
    text = re.sub(r"已失效|無效", "〔效力用語需人工確認〕", text)
    text = html.escape(text, quote=False)
    text = text.replace("\\", "\\\\")
    text = re.sub(r"([`*_\[\]|])", r"\\\1", text)
    return " ".join(text.splitlines())


def _documents():
    """A 尚未完成或文件檔不存在時，使用組長提供的假資料。"""
    try:
        docs = retriever.load_documents()
    except (NotImplementedError, FileNotFoundError):
        docs = fakes.load_documents()
    return {doc.doc_id: doc.doc_name for doc in docs}


def _cites(cites, names):
    result = []
    for cite in cites:
        doc_id, article = parse_cite(cite)
        # 引用已由上游產生，保留原條號，避免再次正規化時遺失子條。
        name = names.get(doc_id, doc_id + "（文件名待確認）")
        result.append(_text(f"{name} {article}" if article else name))
    return "；".join(result) or "未提供依據"


def _item_name(item_id):
    return _text(ITEM_CATALOG.get(item_id, {}).get("desc", item_id))


def _quantity(value, unit):
    return "未提供" if value is None else f"{value:g} {unit}"


def report_render(report: FinalReport, case: Case) -> str:
    """回傳 Markdown 審查報告（含待補件清單、轉人工項目）。"""
    if report.case_id != case.case_id:
        raise ValueError("案件編號不一致，不能合併報告與案件資料。")
    names = _documents()
    student = case.student
    internship = case.internship
    lines = [
        "# 校外實習審查報告", "",
        "> **初步判定，最終以系辦／實習委員會審查為準**", "",
        f"- 案件編號：{_text(case.case_id)}",
        f"- 整體判定：{VERDICTS[report.overall.value]}", "",
        "## 案件摘要", "",
        f"- 學制：{_text(student.program) if student.program != '其他' else '其他／待確認'}",
        f"- 年級：{student.grade if student.grade is not None else '未提供'}",
        f"- 學分：{_quantity(internship.credits, '學分')}",
        f"- 時數：{_quantity(internship.hours, '小時')}",
        f"- 實習機構：{_text(internship.org_name)}",
        f"- 契約類型：{EMPLOYMENT[internship.employment]}", "",
        "## 審查要件與結果", "",
        "| 要件 | 判定 | 信心等級 | 依據 | 理由 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in report.items:
        cells = [_item_name(item.item_id), VERDICTS[item.verdict.value],
                 CONFIDENCES[item.confidence.value], _cites(item.cites, names), _text(item.reason)]
        lines.append("| " + " | ".join(cells) + " |")
    if not report.items:
        lines.append("| 無審查結果 | — | — | — | — |")

    lines.extend(["", "## 待補件清單", ""])
    if report.missing_docs:
        for code in dict.fromkeys(report.missing_docs):
            lines.append(f"- {_text(DOCS.get(code, code))}")
    else:
        lines.append("無")

    lines.extend(["", "## 需人工確認", ""])
    by_id = {item.item_id: item for item in report.items}
    if not report.human_review_items:
        lines.append("無")
    for item_id in dict.fromkeys(report.human_review_items):
        lines.extend([f"### {_item_name(item_id)}", ""])
        item = by_id.get(item_id)
        if item is None:
            lines.extend(["- 尚未提供該要件的詳細審查結果，請人工確認。", ""])
            continue
        dispute = item.dispute
        if dispute:
            lines.extend([
                f"- 執行代理：{VERDICTS[dispute.exec_verdict.value]}；依據：{_cites(dispute.exec_cites, names)}",
                f"- 查核代理：{VERDICTS[dispute.check_verdict.value]}；依據：{_cites(dispute.check_cites, names)}",
                f"- 不一致類型：{DIFFS[dispute.diff_type.value]}",
                f"- 查核輪次：{dispute.round}",
            ])
        else:
            lines.append("- 未提供雙方爭點卡，請人工確認判定依據。")
        lines.append(f"- 需要確認：{_text(item.reason)}")
        if item.missing_docs:
            lines.append("- 相關待補件：" + "、".join(_text(DOCS.get(code, code)) for code in item.missing_docs))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
