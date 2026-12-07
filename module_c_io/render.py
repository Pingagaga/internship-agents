"""C：輸出呈現（公開介面，簽名不可改）。"""
from common.contracts import Case, FinalReport


def report_render(report: FinalReport, case: Case) -> str:
    """回傳 Markdown 審查報告（含待補件清單、轉人工項目）。"""
    raise NotImplementedError
