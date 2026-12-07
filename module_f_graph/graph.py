"""F：LangGraph 主流程（公開介面）。"""
from common.contracts import Case, FinalReport


def review_case(raw_text: str, case_id: str | None = None, use_fakes: set[str] | None = None) -> tuple[FinalReport, list]:
    """跑完整流程，回傳 (FinalReport, log)。use_fakes 指定哪些模組改用 stubs.fakes，例如 {"A","B"}。"""
    raise NotImplementedError
