"""C：案件前處理（公開介面，簽名不可改）。"""
from common.contracts import Case, ScopeResult


def case_extract(raw_text: str, case_id: str | None = None) -> Case:
    raise NotImplementedError


def scope_check(case: Case, question: str = "") -> ScopeResult:
    raise NotImplementedError
