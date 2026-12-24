"""A：比較結構切塊與固定 500 字、重疊 100 字切塊的檢索表現。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from common.textnorm import cite_matches, normalize
from module_a_corpus.retriever import (_encode_query, _get_model, _score_candidates,
                                       load_chunks, load_documents, _load_embeddings)

ROOT = Path(__file__).resolve().parents[1]
TEXT_DIR = ROOT / "data" / "text"
NOTES_PATH = Path(__file__).with_name("NOTES.md")

# 每題以語料中可直接定位的條號作為標準答案；查詢涵蓋三個案例及比較文件七個主題。
QUESTIONS = [
    ("S2 保險責任", "實習傷害保險保費由誰負擔", "SCH-IMPL-20250501:第9點"),
    ("S2 系級保險規定", "企業自行決定學生薪資與保險", "DEPT-IMPL-20141008:第4條"),
    ("S2 適用規則", "系級學生申請產業實習資格", "DEPT-IMPL-20141008:第2條"),
    ("S2 學分時數", "每一學分實習時數上限", "SCH-IMPL-20250501:第4點"),
    ("S2 學期時數", "單一學期實習總時數上限", "SCH-IMPL-20250501:第4點"),
    ("S2 系級每週天數", "大四下學期實習每週三點五天", "DEPT-NOTICE-20261206:p1"),
    ("S2 合約", "實習合作契約應載明事項", "MOE-LAW-COOP-20250623:第6-1條第1項第3款"),
    ("N02 每學分上限", "6 學分 600 小時是否超過每學分 80 小時", "SCH-IMPL-20250501:第4點"),
    ("N02 學期上限", "600 小時是否超過單一學期 720 小時", "SCH-IMPL-20250501:第4點"),
    ("D01 實質僱傭", "契約非僱傭但有指揮監督和考核如何判斷", "MOE-LAW-COOP-20250623:第6-1條第1項第3款"),
    ("D01 保險", "僱傭型實習的保險責任", "SCH-IMPL-20250501:第9點"),
    ("比較 保險", "實習傷害保險費用由學校或企業支付", "SCH-IMPL-20250501:第9點"),
    ("比較 時數", "每學分實習時數及學期上限", "SCH-IMPL-20250501:第4點"),
    ("比較 訪視", "學校老師定期到實習機構訪視", "SCH-IMPL-20250501:第11點"),
    ("比較 成績", "校外實習成績評定標準", "SCH-IMPL-20250501:第14點"),
    ("比較 委員會", "系級產業實習委員會任務", "DEPT-COMMITTEE-20140521:第2條"),
    ("比較 終止", "學生不適應時轉換或終止實習", "SCH-IMPL-20250501:第12點"),
    ("比較 機構尋找", "教師洽詢並公告實習機構名額", "DEPT-IMPL-20141008:第3條"),
    ("D06 20:47 第二輪機構審查", "求職網站自行媒合機構擔任實習單位之法令限制與資格審查", "SCH-IMPL-20250501:第5點"),
    ("D06 21:01 機構資格查詢", "學生自行開發資訊公司登記與非派遣業務認定標準", "SCH-IMPL-20250501:第5點"),
    ("D06 21:20 第一輪機構資格", "教育部專科以上學校校外實習機構基本條件與資格審查標準", "SCH-IMPL-20250501:第5點"),
    ("D06 21:20 第二輪自行媒合", "學生自行求職網站媒合之實習機構是否符合教育部合作機構認定標準", "SCH-IMPL-20250501:第5點"),
    ("D07 20:48 第一個漏召回查詢", "教育部認定合作企業無違反勞動法規紀錄之查核基準", "SCH-IMPL-20250501:第5點"),
    ("D07 20:48 第二個漏召回查詢", "初次合作且未經系上事先評估之實習機構資格限制", "SCH-IMPL-20250501:第5點"),
    ("D07 21:03 通用評估查詢", "專科以上學校辦理校外實習機構評估訪視辦法", "SCH-IMPL-20250501:第5點"),
    ("D07 21:03 曾命中查詢", "第一次合作實習機構事前評估與事後訪視規定", "SCH-IMPL-20250501:第5點"),
]


def _fixed_chunks():
    """建立固定長度基準切塊，並依字元位置連回原結構切塊的 cite。"""
    documents = {d.doc_id: d for d in load_documents()}
    by_doc = {}
    for c in load_chunks():
        by_doc.setdefault(c.doc_id, []).append(c)

    rows = []
    for doc_id, doc in documents.items():
        path = TEXT_DIR / f"{doc_id}.txt"
        source = normalize(path.read_text(encoding="utf-8")) if path.exists() else ""
        if not source:
            continue
        spans = []
        for c in by_doc.get(doc_id, []):
            norm = normalize(c.text)
            start = source.find(norm) if norm else -1
            if start < 0 and norm:
                # PDF 抽取可能在邊界加入冒號或欄位分隔；用較短的正文錨點定位。
                for width in (100, 60, 30):
                    anchor = norm[:width]
                    start = source.find(anchor)
                    if start >= 0:
                        break
            if start >= 0:
                spans.append((start, start + min(len(norm), len(source) - start), c.cite))
        for start in range(0, len(source), 400):
            text = source[start:start + 500]
            if not text:
                break
            end = start + len(text)
            overlap = {}
            for left, right, cite in spans:
                amount = max(0, min(end, right) - max(start, left))
                if amount:
                    overlap[cite] = overlap.get(cite, 0) + amount
            cites = sorted(overlap, key=overlap.get, reverse=True)
            if not cites:
                cites = [f"{doc_id}:p1"]
            rows.append((doc_id, cites, f"【{doc.doc_name} {cites[0].partition(':')[2]}】\n{text}"))
    return rows


def _rank_fixed(qvec: np.ndarray, vectors: np.ndarray) -> list[int]:
    """回傳固定切塊依單位向量內積排序的索引。"""
    return np.argsort(-(vectors @ qvec), kind="mergesort").tolist()


def _metrics(ranks: list[int | None]) -> tuple[float, float, float]:
    n = len(ranks)
    return (sum(r is not None and r <= 3 for r in ranks) / n,
            sum(r is not None and r <= 5 for r in ranks) / n,
            sum(r for r in ranks if r is not None) / max(1, sum(r is not None for r in ranks)))


def _source_has_article(gold: str) -> bool:
    """檢查正確條號的阿拉伯數字或中文數字寫法是否出現在來源文字。"""
    doc_id, _, article = gold.partition(":")
    path = TEXT_DIR / f"{doc_id}.txt"
    if not path.exists():
        return False
    source = normalize(path.read_text(encoding="utf-8"))
    if article.startswith("p"):
        return bool(source)
    chinese = "零一二三四五六七八九"

    def to_cn(number: str) -> str:
        value = int(number)
        if value < 10:
            return chinese[value]
        if value < 20:
            return "十" + (chinese[value % 10] if value % 10 else "")
        if value < 100:
            return chinese[value // 10] + "十" + (chinese[value % 10] if value % 10 else "")
        return match.group(0)

    variant = re.sub(r"第(\d+)-(\d+)條", lambda m: f"第{to_cn(m[1])}條之{to_cn(m[2])}", article)
    variant = re.sub(r"第(\d+)(條|點|項|款|目)", lambda m: f"第{to_cn(m[1])}{m[2]}", variant)
    candidates = [article, variant]
    if article.startswith("第") and "點" in article:
        point = re.match(r"第(\d+)點", article)
        if point:
            candidates.append(f"{to_cn(point[1])}、")
    return any(normalize(candidate) in source for candidate in candidates)


def evaluate() -> str:
    """執行 18 題檢索評測，回傳並更新 NOTES.md 的結果表。"""
    chunks = load_chunks()
    vectors = _load_embeddings()
    if len(chunks) != len(vectors):
        raise ValueError("chunks 與 embeddings 筆數不同，請先重建語料索引")
    fixed = _fixed_chunks()
    norms = [normalize(ch.text) for ch in chunks]
    model = _get_model()
    # BGE-M3 的 CPU 推論在高核心數環境易因過度平行而變慢，限制執行緒數。
    try:
        import torch

        torch.set_num_threads(min(8, torch.get_num_threads()))
    except ImportError:
        pass
    fixed_texts = [row[2] for row in fixed]
    fixed_vectors = np.asarray(model.encode(fixed_texts, normalize_embeddings=True,
                                           show_progress_bar=True, batch_size=32), dtype=np.float32)
    structure_ranks: list[int | None] = []
    fixed_ranks: list[int | None] = []
    rows = []

    for label, query, gold in QUESTIONS:
        qvec = _encode_query(query)
        order = np.argsort(-_score_candidates(query, qvec, norms, list(range(len(chunks))),
                                               vectors, [ch.doc_id for ch in chunks]),
                           kind="mergesort")
        struct_rank = next((rank for rank, idx in enumerate(order, 1)
                            if cite_matches(gold, chunks[int(idx)].cite)), None)
        fixed_order = _rank_fixed(qvec, fixed_vectors)
        fixed_rank = next((rank for rank, idx in enumerate(fixed_order, 1)
                           if any(cite_matches(gold, cite) for cite in fixed[idx][1])), None)
        structure_ranks.append(struct_rank)
        fixed_ranks.append(fixed_rank)
        if struct_rank is None:
            reason = "解析壞了" if _source_has_article(gold) else "本來就沒有"
        elif struct_rank > 5:
            reason = "排序沒排上：正確 cite 在索引但未進前 5"
        elif fixed_rank is None:
            reason = "切壞了：固定切塊未能對應正確 cite"
        else:
            reason = "命中"
        rows.append((label, gold, struct_rank, fixed_rank, reason))

    s3, s5, sr = _metrics(structure_ranks)
    f3, f5, fr = _metrics(fixed_ranks)
    lines = [
        "", "## 檢索評測", "", "執行：`python -m module_a_corpus.eval_retrieval`。使用 `BAAI/bge-m3` 單位向量內積；固定基準以 normalize 後每 500 字切塊、重疊 100 字。",
        "", "| 切法 | Recall@3 | Recall@5 | first_hit_rank 平均 |", "|---|---:|---:|---:|",
        f"| 依結構切 | {s3:.3f} | {s5:.3f} | {sr:.2f} |", f"| 固定 500／重疊 100 | {f3:.3f} | {f5:.3f} | {fr:.2f} |",
        "", "| 題目 | 正確 cite | 結構切排名 | 固定切排名 | 失敗分類 |", "|---|---|---:|---:|---|",
    ]
    lines.extend(f"| {a} | `{b}` | {c or '未命中'} | {d or '未命中'} | {e} |" for a, b, c, d, e in rows)
    section = "\n".join(lines) + "\n"
    prior = NOTES_PATH.read_text(encoding="utf-8") if NOTES_PATH.exists() else "# A 模組：解析與檢索紀錄\n"
    marker = "\n## 檢索評測"
    prior = prior.split(marker)[0].rstrip() + section
    NOTES_PATH.write_text(prior, encoding="utf-8")
    return section


def main() -> None:
    """執行評測並輸出指標表。"""
    print(evaluate())


if __name__ == "__main__":
    main()
