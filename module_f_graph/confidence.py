"""依裁決階段的程式查核結果計算信心。"""

from collections.abc import Sequence

from common.contracts import CitationCheck, Confidence, DocStatus


def confidence_for(
    citations: Sequence[CitationCheck],
    *,
    needs_human: bool,
    agreed_in_first_round: bool,
    has_conflict: bool,
    checker_added_cites: bool,
) -> Confidence:
    """依引用效力、收斂輪次及衝突狀態給定信心。"""
    if needs_human or not citations or any(
        not citation.exists or citation.status != DocStatus.CURRENT
        for citation in citations
    ):
        return Confidence.LOW
    if agreed_in_first_round and not has_conflict and not checker_added_cites:
        return Confidence.HIGH
    return Confidence.MEDIUM
