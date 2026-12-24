"""使用規則與引用查核結果裁決逐要件判定。"""

from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import cache
from typing import TYPE_CHECKING

from common.contracts import (
    CitationCheck, Confidence, DiffType, DisputeCard, DocStatus, Document,
    ErrorType, FinalItem, FinalReport, ItemType, Level, PrecedenceResult, Verdict,
)
from common.textnorm import parse_cite

from .citations import clean_cites
from .confidence import confidence_for

_SEARCH_REVIEW_NOTE = "查核代理未完成獨立檢索，請人工核對引文"

if TYPE_CHECKING:
    from .graph import _State

_VERDICT_NAMES = {
    Verdict.PASS: "「符合」", Verdict.FAIL: "「不符合」",
    Verdict.INSUFFICIENT: "「證據不足」", Verdict.DISPUTED: "「有爭議」",
}


def overall_verdict(item_verdicts: Iterable[Verdict]) -> Verdict:
    """依規格聚合要件判定，空清單視為證據不足。"""
    verdicts = set(item_verdicts)
    for verdict in (Verdict.FAIL, Verdict.DISPUTED, Verdict.INSUFFICIENT):
        if verdict in verdicts:
            return verdict
    return Verdict.PASS if verdicts else Verdict.INSUFFICIENT


def _related_versions(left: str, right: str, documents: dict[str, Document]) -> bool:
    for newer, older in ((left, right), (right, left)):
        pending = [newer]
        seen = {newer}
        while pending:
            document = documents.get(pending.pop())
            if document is None:
                continue
            if older in document.supersedes:
                return True
            pending.extend(doc_id for doc_id in document.supersedes if doc_id not in seen)
            seen.update(document.supersedes)
    return False


def _diff_type(item_type, exec_cites, check_cites, verify, load_documents):
    if item_type == ItemType.THRESHOLD:
        return DiffType.VALUE
    if item_type == ItemType.FACT:
        return DiffType.FACT
    exec_only = set(exec_cites) - set(check_cites)
    check_only = set(check_cites) - set(exec_cites)
    if not exec_only or not check_only:
        return DiffType.ARTICLE
    documents = load_documents()
    for exec_cite in exec_only:
        left = parse_cite(exec_cite)[0]
        for check_cite in check_only:
            right = parse_cite(check_cite)[0]
            if left == right:
                continue
            left_level = documents[left].level if left in documents else verify(exec_cite).level
            right_level = documents[right].level if right in documents else verify(check_cite).level
            if left_level and right_level and left_level != right_level:
                return DiffType.VERSION
            if _related_versions(left, right, documents):
                return DiffType.VERSION
    return DiffType.ARTICLE


def adjudicate(
    state: "_State",
    rule_precedence: Callable[[list[str]], PrecedenceResult],
    citation_verify: Callable[[str], CitationCheck],
    load_documents: Callable[[], list[Document]],
) -> tuple[FinalReport, list[DisputeCard], str]:
    """回傳初步報告、需要再次查核的爭點卡與裁決紀錄。"""
    verify = cache(citation_verify)

    @cache
    def documents():
        return {document.doc_id: document for document in load_documents()}

    claims = {claim.item_id: claim for claim in state["exec_output"].claims}
    reviews = {review.item_id: review for review in state["check_output"].reviews}
    results = {result.item_id: result for result in state["rule_results"]}
    first_cards = {card.item_id: card for card in state["dispute_cards"]}
    first_items = {item.item_id: item for item in state["final"].items} if state["round"] == 2 else {}
    conflicts = defaultdict(list)
    for conflict in state["conflicts"]:
        precedence = rule_precedence(conflict.cites)
        doc_ids = {parse_cite(cite)[0] for cite in conflict.cites}
        levels = {documents()[doc_id].level for doc_id in doc_ids if doc_id in documents()}
        needs_human = precedence.status == "needs_human" or (Level.DEPT in levels and len(levels) > 1)
        for item_id in conflict.item_ids:
            conflicts[item_id].append((conflict, precedence, needs_human))

    notes, pending, items = [], [], []
    search_ok = state["check_output"].search_ok
    if search_ok is False:
        notes.append("查核代理檢索工具故障")
    elif search_ok is None:
        notes.append("查核代理未執行檢索或狀態未知")
    for item in state["case"].items:
        item_id = item.item_id
        if item_id in first_items and item_id not in first_cards:
            items.append(first_items[item_id])
            continue

        claim, review = claims.get(item_id), reviews.get(item_id)
        result = results[item_id]
        exec_cites, bad_exec_cite = clean_cites(claim.cites if claim else [], documents())
        check_cites, bad_check_cite = clean_cites(
            [*review.cites, *review.added_cites] if review else [], documents(),
        )
        bad_agent_cite = bad_exec_cite or bad_check_cite
        if bad_agent_cite:
            notes.append(f"{item_id} 引用格式錯誤或文件代號未登錄")
        agent_cites = list(dict.fromkeys([*exec_cites, *check_cites]))
        incomplete = not state["check_output"].completeness_ok or (
            review is not None and review.error_type == ErrorType.INCOMPLETE
        )
        agrees = bool(
            claim and review and not incomplete and review.agrees and claim.verdict == review.verdict
        )
        card = first_cards.get(item_id)
        if not agrees:
            card = DisputeCard(
                item_id=item_id,
                exec_verdict=claim.verdict if claim else Verdict.INSUFFICIENT,
                exec_cites=exec_cites,
                check_verdict=review.verdict if review else Verdict.INSUFFICIENT,
                check_cites=check_cites,
                diff_type=_diff_type(item.type, exec_cites, check_cites, verify, documents),
                round=state["round"],
                open_facts=review.open_facts if review else [],
            )

        item_conflicts = conflicts[item_id]
        human_conflicts = [conflict for conflict, _, needs_human in item_conflicts if needs_human]
        cites = agent_cites
        human_reason = "代理判定需人工確認"
        retry = False
        verified_basis = False
        lacks_input = False
        first_round_agreement = agrees and not bad_agent_cite and state["round"] == 1
        if human_conflicts:
            human_reason = "規章衝突"
            cites = list(dict.fromkeys(cite for conflict in human_conflicts for cite in conflict.cites))
            verdict, reason = Verdict.DISPUTED, "規章衝突，需人工確認：" + "、".join(
                conflict.topic for conflict in human_conflicts
            )
        elif item.type == ItemType.FACT:
            human_reason = "事實認定需人工確認"
            cites = list(dict.fromkeys([*agent_cites, *result.cites]))
            verdict, reason = Verdict.DISPUTED, "事實認定需人工確認"
        elif result.missing_docs or result.missing_fields:
            cites = result.cites or agent_cites
            missing = "、".join([*result.missing_docs, *result.missing_fields])
            verdict, reason = Verdict.INSUFFICIENT, f"缺少審查資料：{missing}"
            lacks_input = True
            first_round_agreement = first_round_agreement and claim.verdict == verdict
        elif item.type == ItemType.THRESHOLD and result.applicable and result.passed is not None:
            verdict = Verdict.PASS if result.passed else Verdict.FAIL
            # 可重算的程式門檻是實質依據。E 目前未回傳逐要件的證據支持狀態。
            verified_basis = True
            cites, reason = result.cites, result.formula or "採用規則計算結果"
            wrong_agents = [name for name, output in (("執行", claim), ("查核", review))
                            if output is not None and output.verdict != verdict]
            if wrong_agents:
                notes.append(f"{item_id} 代理錯誤（{'、'.join(wrong_agents)}），採程式計算結果")
            first_round_agreement = (
                first_round_agreement and claim.verdict == verdict and bool(agent_cites)
                and all(verify(cite).exists and verify(cite).status == DocStatus.CURRENT
                        for cite in agent_cites)
            )
        else:
            preferred_cites = set()
            competing_cites = set()
            missing_preferred = False
            for conflict, precedence, _ in item_conflicts:
                selected, _ = clean_cites([precedence.preferred] if precedence.preferred else [], documents())
                alternatives, _ = clean_cites(conflict.cites, documents())
                if not selected or selected[0] not in alternatives or selected[0] not in agent_cites:
                    missing_preferred = True
                    notes.append(
                        f"{item_id} 規章衝突 {conflict.conflict_id} 缺少優先條文依據；"
                        f"衝突引用：{'、'.join(alternatives)}"
                    )
                    continue
                preferred = selected[0]
                preferred_cites.add(preferred)
                competing_cites.update(cite for cite in alternatives if cite != preferred)
                notes.append(
                    f"{item_id} 規章衝突 {conflict.conflict_id} 採用 {preferred}；"
                    f"衝突引用：{'、'.join(alternatives)}"
                )
            excluded = competing_cites - preferred_cites
            cites = [cite for cite in agent_cites if cite not in excluded]
            if agrees and not review.judged:
                # 查核模型沒有給出判定（例如忙線），所謂一致只是沿用執行代理的判定，不可採用。
                human_reason = "查核代理未完成查核"
                verdict = Verdict.DISPUTED
                reason = "；".join(part for part in (f"{human_reason}，需人工確認", review.feedback) if part)
            elif agrees:
                verdict = review.verdict
                reason = review.feedback or claim.reasoning or "兩代理判定一致"
            else:
                human_reason = "查核結果不完整" if incomplete else "兩代理判定未收斂"
                verdict, reason = Verdict.DISPUTED, human_reason
                if claim and review:
                    # 寫出兩邊的判定與查核理由，讀報告的人才知道在爭什麼。
                    reason += (f"：執行代理判{_VERDICT_NAMES[claim.verdict]}，"
                               f"查核代理判{_VERDICT_NAMES[review.verdict]}")
                    reason += f"（{review.feedback}）" if review.feedback else ""

            citation_error = bad_agent_cite or not cites or any(
                not verify(cite).exists or verify(cite).status == DocStatus.AMENDED for cite in cites
            )
            if citation_error or missing_preferred:
                if bad_agent_cite:
                    human_reason = "引用格式錯誤或文件代號未登錄"
                elif missing_preferred:
                    human_reason = "判定缺少優先條文依據"
                else:
                    human_reason = "引用不存在、已修正或未提供"
                reason = f"{human_reason}，需人工確認"
                verdict = Verdict.DISPUTED
                if agrees:
                    card = DisputeCard(
                        item_id=item_id, exec_verdict=claim.verdict, exec_cites=exec_cites,
                        check_verdict=review.verdict, check_cites=check_cites,
                        diff_type=_diff_type(item.type, exec_cites, check_cites, verify, documents),
                        round=state["round"],
                        open_facts=review.open_facts,
                    )
            if state["round"] == 1 and card is not None and (not agrees or citation_error or missing_preferred):
                pending.append(card)
                retry = True

        confidence = confidence_for(
            [verify(cite) for cite in cites],
            needs_human=verdict == Verdict.DISPUTED,
            agreed_in_first_round=first_round_agreement,
            has_conflict=bool(item_conflicts),
            checker_added_cites=bool(set(check_cites).intersection(cites) - set(exec_cites)),
            verified_basis=verified_basis,
            search_ok=search_ok,
        )
        if confidence == Confidence.LOW and verdict != Verdict.DISPUTED:
            human_reason = "引用條號或效力待確認"
            # 門檻題保留已算出的結果，讓人工分得出「數值不符」與「依據效力待確認」。
            # 缺資料時同樣保留，學生才知道要補什麼。
            known = (f"規則計算{'符合' if verdict == Verdict.PASS else '不符合'}（{reason}）；"
                     if verified_basis else f"{reason}；" if lacks_input else "")
            verdict, reason = Verdict.DISPUTED, f"{known}{human_reason}，需人工確認"
        if verdict == Verdict.DISPUTED and not retry:
            notes.append(f"{item_id} 轉人工：{human_reason}")
        if search_ok is not True and _SEARCH_REVIEW_NOTE not in reason:
            reason = f"{reason}；{_SEARCH_REVIEW_NOTE}" if reason else _SEARCH_REVIEW_NOTE
        items.append(FinalItem(
            item_id=item_id, verdict=verdict, confidence=confidence, cites=cites,
            reason=reason, missing_docs=result.missing_docs, missing_fields=result.missing_fields,
            dispute=card,
        ))

    report = FinalReport(
        case_id=state["case"].case_id, overall=overall_verdict(item.verdict for item in items),
        preliminary=True, items=items,
        missing_docs=list(dict.fromkeys(doc for item in items for doc in item.missing_docs)),
        missing_fields=list(dict.fromkeys(field for item in items for field in item.missing_fields)),
        human_review_items=[item.item_id for item in items if item.verdict == Verdict.DISPUTED],
    )
    return report, pending, "；".join(notes)
