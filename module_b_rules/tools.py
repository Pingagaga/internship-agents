"""B：規則與確定性工具（公開介面，簽名不可改）。全部不呼叫 LLM。

規則內容在 data/rules/rules.yaml 與 data/rules/conflicts.yaml，這裡只有計算與比對邏輯。
"""
from __future__ import annotations

import re
import warnings
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from common.contracts import (ITEM_CATALOG, LEVEL_RANK, Case, Chunk, CitationCheck, Conflict,
                              Document, ItemType, Level, PrecedenceResult, ResolveResult,
                              RuleCheckResult)
from common.textnorm import canon_article, normalize, parse_cite

RULES_DIR = Path(__file__).resolve().parents[1] / "data" / "rules"

_OPS = {
    "<=": (lambda a, b: a <= b, "≤", ">"),
    ">=": (lambda a, b: a >= b, "≥", "<"),
    "==": (lambda a, b: a == b, "=", "≠"),
}

_CN_DIGITS = "零一二三四五六七八九"


def _number_forms(value: str) -> str:
    """Match Arabic or ordinary Chinese numbering used by subsection markers."""
    n = int(value)
    if n < 10:
        chinese = _CN_DIGITS[n]
    elif n < 20:
        chinese = "十" + (_CN_DIGITS[n % 10] if n % 10 else "")
    elif n < 100:
        chinese = _CN_DIGITS[n // 10] + "十" + (_CN_DIGITS[n % 10] if n % 10 else "")
    else:
        chinese = str(n)
    return f"(?:{n}|{chinese})"


# ───────────────────────── 讀規則檔與規章庫 ─────────────────────────

@lru_cache(maxsize=None)
def _load_yaml(name: str) -> dict:
    """讀 data/rules/ 底下的 yaml（只讀一次）。"""
    return yaml.safe_load((RULES_DIR / name).read_text(encoding="utf-8"))


def _rule(item_id: str) -> dict:
    """取出 rules.yaml 中某個要件的規則。"""
    for r in _load_yaml("rules.yaml")["rules"]:
        if r["item_id"] == item_id:
            return r
    raise ValueError(f"rules.yaml 沒有要件 {item_id}，item_id 必須來自 ITEM_CATALOG")


def _corpus(name: str, *args) -> Any:
    """呼叫 A 的函式；只有 A 還是骨架（NotImplementedError）時才改用 stubs.fakes。

    A 已實作但缺切塊檔時照樣丟出錯誤，不默默換成假資料。
    """
    from module_a_corpus import retriever
    try:
        return getattr(retriever, name)(*args)
    except NotImplementedError:
        from stubs import fakes
        return getattr(fakes, name)(*args)


def _load_documents() -> list[Document]:
    """讀文件登錄表。A 還沒產出 documents.csv 時改讀 documents.seed.csv，並發出警告。

    seed 是小組的正式清單，A 產生 documents.csv 時只改 note 欄，這裡用到的欄位都相同。
    """
    try:
        return _corpus("load_documents")
    except FileNotFoundError:
        from stubs import fakes
        warnings.warn("找不到 data/meta/documents.csv，暫時改讀 documents.seed.csv；請 A 補上檔案", stacklevel=2)
        return fakes.load_documents()


def _get_chunks_by_cite(cite: str) -> list[Chunk]:
    return _corpus("get_chunks_by_cite", cite)


# ───────────────────────── 案件欄位與數字 ─────────────────────────

def _field(case: Case, name: str) -> Any:
    """依欄位名稱取案件資料（internship 與 student 沒有同名欄位）。沒填回傳 None。"""
    owner = case.internship if name in type(case.internship).model_fields else case.student
    value = getattr(owner, name)
    return None if value in ("", "unknown") else value


def _num(value: Any) -> Decimal:
    """轉成 Decimal，避免 6.7 × 5 這類浮點誤差影響邊界判斷。"""
    return Decimal(str(value))


def _fmt(d: Decimal) -> str:
    """數字轉文字，不留多餘的 0，也不用科學記號。"""
    return format(d.normalize(), "f")


def _match(case: Case, cond: dict[str, list]) -> tuple[bool, list[str]]:
    """檢查 applies_when／match 條件，回傳（是否可能符合, 還沒填的欄位）。

    任一個已填欄位不符合就是 False；沒填的欄位先列出來，不當成符合或不符合。
    """
    unknown = []
    for name, allowed in cond.items():
        value = _field(case, name)
        if value is None:
            unknown.append(name)
        elif value not in allowed:
            return False, []
    return True, unknown


def _value(case: Case, name: str, derive: dict[str, list[str]]) -> tuple[Decimal | None, str]:
    """取計算用的數值與它在式子裡的寫法。

    欄位沒填、但 derive 列的欄位案件都有寫明時，用相乘得到，例：("33.5", "6.7 × 5 = 33.5")。
    """
    value = _field(case, name)
    if value is not None:
        return _num(value), _fmt(_num(value))
    parts = [_field(case, f) for f in derive.get(name, [])]
    if not parts or any(p is None for p in parts):
        return None, ""
    product = Decimal(1)
    for p in parts:
        product *= _num(p)
    return product, " × ".join(_fmt(_num(p)) for p in parts) + f" = {_fmt(product)}"


def _run_checks(case: Case, checks: list[dict], derive: dict) -> tuple[bool, str]:
    """執行門檻計算，回傳（是否全部通過, 人看得懂的式子）。呼叫前要先確認沒有缺欄位。"""
    ok_all, texts = True, []
    for c in checks:
        value, left = _value(case, c["value"], derive)
        limit, right = _num(c["limit"]), _fmt(_num(c["limit"]))
        if "times" in c:
            factor = _num(_field(case, c["times"]))
            limit *= factor
            right = f"{right} × {_fmt(factor)} = {_fmt(limit)}"
        compare, yes, no = _OPS[c["op"]]
        ok = compare(value, limit)
        ok_all = ok_all and ok
        label = f"{c['label']} " if c.get("label") else ""
        texts.append(f"{label}{left} {yes if ok else no} {right}")
    return ok_all, "；".join(texts)


def _cites(case: Case, rule: dict) -> list[str]:
    """規則的固定條號，加上依案件欄位值對應的條號（cites_by）。"""
    out = list(rule.get("cites", []))
    for name, table in rule.get("cites_by", {}).items():
        out += table.get(_field(case, name) or "unknown", [])
    return out


def _expired_evaluation(case: Case, rule: dict) -> list[str]:
    """機構評估確定超過效期時，回傳須補的資料說明；未超過或學年沒寫明時回傳空清單。"""
    validity = rule.get("eval_validity")
    eval_year, academic_year = case.internship.org_eval_year, case.internship.academic_year
    if not validity or eval_year is None or academic_year is None:
        return []
    if academic_year - eval_year <= validity["max_year_gap"]:
        return []
    return [validity["missing_doc"].format(eval_year=eval_year, academic_year=academic_year)]


# ───────────────────────── 公開函式 ─────────────────────────

def rule_check(case: Case, item_id: str) -> RuleCheckResult:
    """用程式檢查單一要件，不呼叫 LLM。

    - 規則不適用本案：applicable=False，formula 說明原因。
    - THRESHOLD：欄位齊全才算出 passed 與 formula；缺任何計算所需欄位時 passed=None，
      missing_fields 列出缺哪些，不判符合也不判不符合。
    - DOCUMENT：比對附件，缺件時 passed=None，missing_docs 列出缺哪些。
    - RULE_TEXT、FACT、APPLICABILITY：不做判斷，passed=None，cites 是候選條號。
      例外：機構評估確定超過效期時，missing_docs 列出須補重新評估紀錄。

    item_id 不在 ITEM_CATALOG 時丟出 ValueError。
    """
    rule = _rule(item_id)
    fits, missing = _match(case, rule.get("applies_when", {}))
    if not fits:
        return RuleCheckResult(item_id=item_id, applicable=False, formula=rule["not_applicable"])

    item_type = ITEM_CATALOG[item_id]["type"]
    cites = _cites(case, rule)

    if item_type == ItemType.DOCUMENT:
        lacking = [d for d in rule["required_docs"] if d not in case.attachments]
        return RuleCheckResult(item_id=item_id, applicable=True, passed=None if lacking else True,
                               formula="" if lacking else rule["attached_note"],
                               cites=cites, missing_docs=lacking)

    if item_type != ItemType.THRESHOLD:
        return RuleCheckResult(item_id=item_id, applicable=True, cites=cites,
                               missing_docs=_expired_evaluation(case, rule))

    derive = rule.get("derive", {})
    checks = rule.get("checks", [])
    required = list(rule.get("required_fields", []))

    if "courses" in rule:
        # 找出學制、年級、學期都不牴觸的課別；一門都沒有就是系級沒有對應課別。
        candidates = [(c, unknown) for c in rule["courses"]
                      for ok, unknown in [_match(case, c["match"])] if ok]
        if not candidates:
            return RuleCheckResult(item_id=item_id, applicable=False, formula=rule["not_applicable"])
        for course, unknown in candidates:
            missing += [f for f in unknown if f not in missing]
            cites += [c for c in course["cites"] if c not in cites]
            required += [c["value"] for c in course["checks"] if c["value"] not in required]
        checks = candidates[0][0]["checks"]   # 有多個候選時一定有欄位沒填，下面會先回傳

    missing += [f for f in required if _value(case, f, derive)[0] is None and f not in missing]
    if missing:
        return RuleCheckResult(item_id=item_id, applicable=True, cites=cites, missing_fields=missing)

    passed, formula = _run_checks(case, checks, derive)
    return RuleCheckResult(item_id=item_id, applicable=True, passed=passed, formula=formula, cites=cites)


def rule_resolve(case: Case) -> ResolveResult:
    """依案件選出適用文件，系級排在最前面。

    只排除明確不適用的：國內／海外手冊不符、委員會設置辦法、重複文件、契約類型不符的範本。
    契約類型未知，或案件正在審 R_EMPLOYMENT_NATURE 時，僱傭與非僱傭範本都保留。
    """
    scope = _load_yaml("rules.yaml")["document_scope"]
    docs = _load_documents()
    reasons: dict[str, str] = {}

    def exclude(doc_ids: list[str], reason: str) -> None:
        for d in doc_ids:
            reasons.setdefault(d, reason)

    exclude(scope["organizational"], "委員會設置辦法屬組織規程，不是申請案的審查要件")
    if case.internship.course_type == "domestic":
        exclude(scope["overseas_only"], "本案為國內實習，海外實習手冊不適用")
    else:
        exclude(scope["domestic_only"], "本案為海外實習，國內實習手冊不適用")

    nature_in_review = any(it.item_id == "R_EMPLOYMENT_NATURE" for it in case.items)
    if not nature_in_review and case.internship.employment == "employment":
        exclude(scope["non_employment_only"], "本案為僱傭型實習，非僱傭型範本不適用")
    elif not nature_in_review and case.internship.employment == "non_employment":
        exclude(scope["employment_only"], "本案為非僱傭型實習，僱傭型範本不適用")

    known = {d.doc_id for d in docs}
    for d in docs:
        if d.duplicate_of and d.duplicate_of in known:
            exclude([d.doc_id], f"內容與 {d.duplicate_of} 相同，改用原始文件")

    kept = sorted((d for d in docs if d.doc_id not in reasons), key=lambda d: LEVEL_RANK[d.level])
    return ResolveResult(
        applicable_doc_ids=[d.doc_id for d in kept],
        excluded=[{"doc_id": d.doc_id, "reason": reasons[d.doc_id]} for d in docs if d.doc_id in reasons])


def rule_conflict(case: Case, doc_ids: list[str]) -> list[Conflict]:
    """回傳本案會遇到的規章衝突。

    條件：conflicts.yaml 標為 conflict、影響的要件在本案中、兩邊都還有文件在 doc_ids 裡。
    回傳的 item_ids 只含本案有審的要件，cites 只含 doc_ids 內的條號。
    """
    in_case = {it.item_id for it in case.items}
    out = []
    for c in _load_yaml("conflicts.yaml")["conflicts"]:
        items = [i for i in c["item_ids"] if i in in_case]
        if c["kind"] != "conflict" or not items or not _match(case, c.get("applies_when", {}))[0]:
            continue
        lower, upper = ([x for x in c["cites"][side] if parse_cite(x)[0] in doc_ids]
                        for side in ("lower", "upper"))
        if lower and upper:
            out.append(Conflict(conflict_id=c["conflict_id"], topic=c["topic"], item_ids=items,
                                cites=lower + upper, summary=c["summary"]))
    return out


def _superseded(doc_id: str, docs: dict[str, Document]) -> set[str]:
    """doc_id 直接或間接取代的所有舊版文件。"""
    seen: set[str] = set()
    todo = list(docs[doc_id].supersedes)
    while todo:
        d = todo.pop()
        if d not in seen:
            seen.add(d)
            todo += docs[d].supersedes if d in docs else []
    return seen


def rule_precedence(cites: list[str]) -> PrecedenceResult:
    """對互相衝突的條號，依小組規則決定採用哪一條；系統不能決定時交給人工。

    判斷順序：系級與上位並存 → 人工；同系列新舊版 → 新版；都不是系級 → 層級較高者；
    其餘（同層級、查不到文件、只有系級）→ 人工。請在兩條以上寫法不同時才呼叫。
    """
    docs = {d.doc_id: d for d in _load_documents()}
    doc_of = {c: parse_cite(c)[0] for c in cites}

    def human(basis: str, note: str) -> PrecedenceResult:
        return PrecedenceResult(cites=cites, basis=basis, status="needs_human", note=note)

    def resolved(preferred: str, basis: str, note: str) -> PrecedenceResult:
        return PrecedenceResult(cites=cites, preferred=preferred, basis=basis, status="resolved", note=note)

    unknown = [d for d in doc_of.values() if d not in docs]
    if not cites or unknown:
        return human("NONE", f"規章庫查不到文件 {'、'.join(unknown)}，無法比較層級，請人工確認"
                     if unknown else "沒有可比較的條號，請人工確認")

    level = {c: docs[d].level for c, d in doc_of.items()}
    if Level.DEPT in level.values() and any(lv != Level.DEPT for lv in level.values()):
        return human("DEPT_FIRST", "系級與上位規定對同一事項寫法不同，系統不自行選擇，請人工確認")

    for c, d in doc_of.items():
        others = [doc_of[x] for x in doc_of if x != c]
        if others and set(others) <= _superseded(d, docs):
            return resolved(c, "NEWER_VERSION", f"{docs[d].doc_name}（{docs[d].date}）是同一文件的較新版本，採用新版")

    if Level.DEPT not in level.values():
        top_rank = max(LEVEL_RANK[lv] for lv in level.values())
        top = [c for c, lv in level.items() if LEVEL_RANK[lv] == top_rank]
        if len(top) == 1:
            return resolved(top[0], "HIGHER_LEVEL", f"比較的條號中沒有系級規定，採用層級較高的{docs[doc_of[top[0]]].doc_name}")

    return human("NONE", "條號層級相同且沒有新舊版紀錄，系統無法決定，請人工確認")


def _canon_cite(cite: str) -> tuple[str, str]:
    """把 cite 拆成（doc_id, 正規化後的條號）。每個條號只呼叫一次 canon_article。

    canon_article 會把「第6-1條」整段漏掉（已回報 F），所以先改寫成它看得懂的「第6條之1」。
    不是「第X條／點」的條號（p1、Q12）保持原樣。
    """
    doc_id, art = parse_cite(normalize(cite))
    readable = re.sub(r"第(\d+)-(\d+)([條點項款目])", r"第\1\3之\2", art)
    return doc_id, canon_article(readable) or art


def citation_verify(cite: str) -> CitationCheck:
    """查核條號是否存在於規章庫，並回報效力狀態、層級與該條前 200 字。

    條號寫法不同（第四點第二款／第4點第2款）但指到同一條會對上。
    exists 只有在完整條號可確認時才為 True。若只找到父條文，回報
    parent_exists=True、exact_exists=False，避免以父條文代替不存在的子項。
    反過來，規章庫只存了下層小段時，它們的上層條號算存在。
    """
    doc_id, art = _canon_cite(cite)
    hits = _get_chunks_by_cite(f"{doc_id}:{art}") if art else []
    if not art.startswith("第"):
        # 頁碼與 Q 編號要完全相同；cite_matches 用前綴比對，會把 Q123 對到 Q12。
        hits = [c for c in hits if parse_cite(c.cite)[1] == art]
    if not hits:
        return CitationCheck(cite=cite, exists=False)

    # 優先用條號完全相同的切塊，其次是上層（點），最後才是下層（款）。
    def closeness(c: Chunk) -> int:
        found = parse_cite(c.cite)[1]
        return 0 if found == art else 1 if art.startswith(found) else 2

    best = min(hits, key=closeness)
    # 條號完全相同，或規章庫只存了它底下的小段（查第6-2條，庫裡是第6-2條第1項第1款），都算存在。
    # 後者必須以單位結尾，否則沒寫完的「第4」會被當成第4點的上層。
    complete = art.endswith(("條", "點", "項", "款", "目"))
    exact = any(found == art or (complete and found.startswith(art))
                for found in (parse_cite(c.cite)[1] for c in hits))
    parent_only = not exact and any(art.startswith(parse_cite(c.cite)[1]) for c in hits)
    if parent_only:
        # A 的點級切塊仍包含款次文字；確認每個額外層級的標記確實在原文中。
        parent = min((c for c in hits if art.startswith(parse_cite(c.cite)[1])),
                     key=lambda c: len(parse_cite(c.cite)[1]))
        parent_art = parse_cite(parent.cite)[1]
        suffix = art[len(parent_art):]
        markers = re.findall(r"第([0-9]+)(條|點|項|款|目)", suffix)
        exact = bool(markers) and all(
            re.search(rf"(?:[（(]\s*{_number_forms(n)}\s*[）)]|(?:^|\n)\s*{_number_forms(n)}[、.．])",
                      parent.text)
            for n, kind in markers if kind in {"款", "項", "目"}
        ) and all(kind in {"款", "項", "目"} for _, kind in markers)
        parent_only = not exact
    if not exact and not parent_only:
        return CitationCheck(cite=cite, exists=False)
    doc = next((d for d in _load_documents() if d.doc_id == doc_id), best)
    return CitationCheck(cite=cite, exists=exact, exact_exists=exact, parent_exists=parent_only,
                         status=doc.status, level=doc.level, excerpt=best.text[:200])
