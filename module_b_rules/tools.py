"""B：規則與確定性工具（公開介面，簽名不可改）。全部不呼叫 LLM。"""
from common.contracts import (Case, CitationCheck, Conflict, PrecedenceResult,
                              ResolveResult, RuleCheckResult)


def rule_check(case: Case, item_id: str) -> RuleCheckResult:
    raise NotImplementedError


def rule_resolve(case: Case) -> ResolveResult:
    raise NotImplementedError


def rule_conflict(case: Case, doc_ids: list[str]) -> list[Conflict]:
    raise NotImplementedError


def rule_precedence(cites: list[str]) -> PrecedenceResult:
    raise NotImplementedError


def citation_verify(cite: str) -> CitationCheck:
    raise NotImplementedError
