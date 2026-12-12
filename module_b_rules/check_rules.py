"""檢查 data/rules/ 的規則表有沒有錯，發 PR 前與 A 更新語料後都要跑。

執行：python -m module_b_rules.check_rules
  1. 結構檢查：要件是否齊全、類型與 ITEM_CATALOG 是否一致、文件與要件代碼是否存在、
     衝突編號是否重複、有沒有出現不允許的用詞。
  2. 條號檢查：rules.yaml 與 conflicts.yaml 的每個 cite 都丟給 citation_verify，印出不存在的。
有任何問題時結束代碼為 1。
"""
from __future__ import annotations

import re
import sys
from collections import Counter

from common.contracts import ITEM_CATALOG
from common.textnorm import parse_cite
from module_b_rules import tools

_FORBIDDEN = re.compile("無效|失效")   # 小組規則：任何輸出都不得寫某規定無效／已失效


def collect_cites() -> dict[str, list[str]]:
    """收集兩份 yaml 的所有 cite，回傳 {cite: [出現在哪幾筆]}。"""
    found: dict[str, list[str]] = {}

    def add(cites: list[str], where: str) -> None:
        for c in cites:
            places = found.setdefault(c, [])
            if where not in places:
                places.append(where)

    for r in tools._load_yaml("rules.yaml")["rules"]:
        add(r.get("cites", []), r["item_id"])
        for table in r.get("cites_by", {}).values():
            for cites in table.values():
                add(cites, r["item_id"])
        for course in r.get("courses", []):
            add(course["cites"], r["item_id"])
    for c in tools._load_yaml("conflicts.yaml")["conflicts"]:
        add(c["cites"]["lower"] + c["cites"]["upper"], c["conflict_id"])
    return found


def structure_problems() -> list[str]:
    """檢查兩份 yaml 的結構，回傳問題說明；沒有問題回傳空清單。"""
    problems = []
    rules = tools._load_yaml("rules.yaml")["rules"]
    conflicts = tools._load_yaml("conflicts.yaml")["conflicts"]
    scope = tools._load_yaml("rules.yaml")["document_scope"]
    known_docs = {d.doc_id for d in tools._load_documents()}

    count = Counter(r["item_id"] for r in rules)
    problems += [f"rules.yaml 缺少要件 {i}" for i in ITEM_CATALOG if i not in count]
    problems += [f"rules.yaml 的 {i} 不在 ITEM_CATALOG" for i in count if i not in ITEM_CATALOG]
    problems += [f"rules.yaml 的 {i} 重複 {n} 筆" for i, n in count.items() if n > 1]
    for r in rules:
        item = ITEM_CATALOG.get(r["item_id"])
        if item and r["type"] != item["type"].value:
            problems.append(f"{r['item_id']} 的 type 是 {r['type']}，ITEM_CATALOG 是 {item['type'].value}")

    count = Counter(c["conflict_id"] for c in conflicts)
    problems += [f"conflicts.yaml 的編號 {i} 重複 {n} 筆" for i, n in count.items() if n > 1]
    for c in conflicts:
        cid = c["conflict_id"]
        if c["kind"] not in ("conflict", "complementary"):
            problems.append(f"{cid} 的 kind 不可以是 {c['kind']}")
        problems += [f"{cid} 的要件 {i} 不在 ITEM_CATALOG" for i in c["item_ids"] if i not in ITEM_CATALOG]
        problems += [f"{cid} 的 cites.{side} 是空的" for side in ("lower", "upper") if not c["cites"][side]]

    doc_ids = {d for ids in scope.values() for d in ids} | {parse_cite(c)[0] for c in collect_cites()}
    problems += [f"文件登錄表沒有 {d}" for d in sorted(doc_ids - known_docs)]

    for name in ("rules.yaml", "conflicts.yaml"):
        if _FORBIDDEN.search(str(tools._load_yaml(name))):
            problems.append(f"{name} 出現不允許的用詞（無效／失效）")
    return problems


def missing_cites() -> dict[str, list[str]]:
    """回傳規章庫中不存在的 cite 與它出現的位置。"""
    return {c: where for c, where in collect_cites().items() if not tools.citation_verify(c).exists}


def using_fakes() -> bool:
    """A 的切塊是否還沒接上（目前用的是 stubs.fakes 的少量範例）。"""
    from module_a_corpus import retriever
    try:
        retriever.load_chunks()
        return False
    except NotImplementedError:
        return True


def main() -> int:
    """印出檢查結果，回傳結束代碼（0＝沒有問題）。"""
    fakes = using_fakes()
    print("規章庫來源：" + ("stubs.fakes（範例切塊不完整，條號不存在屬預期）" if fakes else "module_a_corpus"))

    problems = structure_problems()
    print(f"結構問題：{len(problems)} 筆")
    for p in problems:
        print(f"  - {p}")

    missing = missing_cites()
    print(f"不存在的條號：{len(missing)} 筆（共檢查 {len(collect_cites())} 個）")
    for cite, where in missing.items():
        print(f"  - {cite}（{'、'.join(where)}）")
    return 1 if problems or missing else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
