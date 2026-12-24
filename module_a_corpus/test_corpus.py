"""校級實施要點換版後的切塊檢查（不需要 Embedding 模型）。"""
import json
import re

import numpy as np
import pytest

from common.textnorm import normalize
from module_a_corpus.build_corpus import (EMB_PATH, INDEX_META_PATH, RAW_DIR, SEED_CSV, TEXT_DIR,
                                          chunk_document, restore_line_breaks)
from module_a_corpus.retriever import get_chunks_by_cite, load_chunks, load_documents

DOC_ID = "SCH-IMPL-20260423"


def _school_chunks():
    return [c for c in load_chunks() if c.doc_id == DOC_ID]


def test_index_sizes_match():
    chunks = load_chunks()
    meta = json.loads(INDEX_META_PATH.read_text(encoding="utf-8"))
    assert len(chunks) == len(np.load(EMB_PATH)) == meta["num_chunks"]
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_registered_files_exist_and_old_version_is_gone():
    names = {p.name for p in RAW_DIR.rglob("*")}
    docs = {d.doc_id: d for d in load_documents()}
    assert docs[DOC_ID].source_file in names and docs[DOC_ID].date == "2026-04-23"
    assert "SCH-IMPL-20250501" not in docs
    assert "SCH-IMPL-20250501" not in SEED_CSV.read_text(encoding="utf-8")


def test_all_twenty_points_are_separate():
    points = [int(re.match(r"第(\d+)點", c.article_id)[1]) for c in _school_chunks()]
    assert sorted(set(points)) == list(range(1, 21)) and points == sorted(points)


@pytest.mark.parametrize("article, sentence", [
    ("第4點", "每一學分校外實習時數至多八十小時"),
    ("第5點第1款", "派員至實習機構評估後，作成紀錄"),
    ("第5點第6款", "勿由學生自行尋覓實習機構"),
    ("第9點第1款", "應為實習學生投保校外實習團體傷害保險，並應負擔保險費用"),
])
def test_cited_article_contains_new_wording(article, sentence):
    hits = get_chunks_by_cite(f"{DOC_ID}:{article}")
    assert any(normalize(sentence) in normalize(c.text) for c in hits)


def test_committed_chunks_match_committed_text():
    doc = next(d for d in load_documents() if d.doc_id == DOC_ID)
    text = (TEXT_DIR / f"{DOC_ID}.txt").read_text(encoding="utf-8")
    assert chunk_document(doc, text) == _school_chunks()


def test_missing_line_break_is_restored_or_reported():
    glued = "程序辦理。六、實習機會媒合流程："
    fixed = restore_line_breaks(DOC_ID, glued)
    assert fixed == "程序辦理。\n六、實習機會媒合流程："
    assert restore_line_breaks(DOC_ID, fixed) == fixed
    with pytest.raises(ValueError, match="恰有一處"):
        restore_line_breaks(DOC_ID, "找不到標題")
