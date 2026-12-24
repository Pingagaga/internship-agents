"""A：離線建庫。執行：python -m module_a_corpus.build_corpus

從頭讀取 data/meta/documents.seed.csv 與 data/raw/，產出：
- data/meta/documents.csv
- data/text/<doc_id>.txt
- data/corpus/chunks.jsonl
- data/corpus/embeddings.npy
- data/corpus/index_meta.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Optional

import numpy as np
import pdfplumber
from odf import teletype
from odf.opendocument import load as load_odt

from common.contracts import Chunk, DocStatus, Document, Level
from common.textnorm import canon_article, cn2int, make_cite
from module_a_corpus.scanned_fallbacks import SCANNED_PDF_FALLBACK

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TEXT_DIR = ROOT / "data" / "text"
SEED_CSV = ROOT / "data" / "meta" / "documents.seed.csv"
DOCS_CSV = ROOT / "data" / "meta" / "documents.csv"
CORPUS_DIR = ROOT / "data" / "corpus"
CHUNKS_PATH = CORPUS_DIR / "chunks.jsonl"
EMB_PATH = CORPUS_DIR / "embeddings.npy"
INDEX_META_PATH = CORPUS_DIR / "index_meta.json"

EMBED_MODEL_NAME = "BAAI/bge-m3"
MAX_ARTICLE_CHARS = 450
MAX_PAGE_CHARS = 800

# 依文件原文核對後補充之 note（保留 seed 的 doc_id 與日期政策）
META_NOTE_OVERRIDES: dict[str, str] = {
    "MOE-GUIDE-DOMESTIC-20231228": "手冊封面標示中華民國 106 年 4 月；檔名日期為高教司公開版日期",
    "MOE-GUIDE-OVERSEAS-20231228": "只適用海外實習；手冊封面標示中華民國 106 年 4 月",
    "MOE-FAQ-REVIEW-V3-20231228": "文件內標示 113.01",
    "MOE-REVIEW-INDICATORS-20231228": "文件內標示 112.11.17",
    "SCH-ACAD-INFO-20261027": "網頁列印日期為 2026-10-27",
    "SCH-CONTRACT-EMP-20261206": "與教育部範本逐字相同；日期為下載日（文件內未載明通過或修正日期，保留檔名日期）",
    "SCH-CONTRACT-NONEMP-20261206": "與教育部範本大致相同（第八條評估主體不同）；日期為下載日（文件內未載明通過或修正日期，保留檔名日期）",
    "DEPT-COMMITTEE-20140521": "103.05.21 經院長核定實施；查無後續修正或廢止紀錄",
    "DEPT-HANDBOOK-20170101": "封面年份為 2017（無具體月日，保留 2017-01-01）；第3～7頁與四份系級獨立檔案內容相同",
    "DEPT-NOTICE-20261206": "日期為下載日（文件內未載明通過或修正日期，保留檔名日期）；內容亦收於2017手冊",
    "DEPT-ORG-FORM-20261206": "表單；日期為下載日（文件內未載明通過或修正日期，保留檔名日期）",
}

# pdftotext -layout 在多欄表格頁會發生欄位交錯錯位，改用 pdfplumber 抽取的頁碼（1-based）
PLUMBER_TABLE_PAGES: dict[str, set[int]] = {
    "MOE-LAW-COOP-REASON-20250623": set(range(2, 11)),
    "MOE-REVIEW-INDICATORS-20231228": {1, 2},
    "MOE-PERF-REPORT-V14-20231228": {5, 6, 7, 8, 9},
    "DEPT-HANDBOOK-20170101": {4, 7, 10, 11, 14},
    "DEPT-ORG-FORM-20261206": {1},
}

# 含「第X條」結構的法規或合約文件
ARTICLE_CHINESE_DOCS = {
    "MOE-LAW-COOP-20250623",
    "SCH-COMMITTEE-20230704",
    "SCH-CONTRACT-EMP-20261206",
    "SCH-CONTRACT-NONEMP-20261206",
    "DEPT-IMPL-20141008",
    "DEPT-COMMITTEE-20140521",
}

# 以「一、二、三…」作為頂層條號的法規／契約文件
TOP_NUMERAL_TO_UNIT: dict[str, str] = {
    "SCH-IMPL-20260423": "點",
    "MOE-CONTRACT-EMP-20231228": "條",
    "MOE-CONTRACT-NONEMP-20231228": "條",
}

# 官方 PDF 本身漏換行，頂層點次黏在前一點句尾；不補換行的話，後面各點會全部併進前一點。
MISSING_LINE_BREAKS: dict[str, tuple[str, ...]] = {
    "SCH-IMPL-20260423": ("六、實習機會媒合流程",),
}

_CN_NUM = r"[0-9一二三四五六七八九十百零〇兩]+"
_ART_BOUNDARY_RE = re.compile(
    rf"(?m)(?=^[ \t]*第[ \t]*{_CN_NUM}[ \t]*條(?:[ \t]*之[ \t]*{_CN_NUM})?(?:[ \t]*[：:（(]|$|[ \t]))"
)
_TOP_NUMERAL_RE = re.compile(rf"(?m)(?=^[ \t]*({_CN_NUM})、)")
_KUAN_PAREN_RE = re.compile(rf"(?m)(?=^[ \t]*[（(]({_CN_NUM})[）)])")
_KUAN_ENUM_RE = re.compile(rf"(?m)(?=^[ \t]*({_CN_NUM})、)")
_FAQ_Q_RE = re.compile(r"(?m)(?=^[ \t]*Q(\d+)[ \t]*[：:])")
_CANON_DASH_ARTICLE_RE = re.compile(r"^(第\d+)-(\d+)條(.*)$")


def _article_for_canon(article_id: str) -> str:
    """將共用 canon_article 不支援的連字號條號轉回可解析寫法。"""
    match = _CANON_DASH_ARTICLE_RE.match(article_id)
    if not match:
        return article_id
    return f"{match.group(1)}條之{match.group(2)}{match.group(3)}"


def _normalize_chunk_article(article_id: str) -> str:
    """正規化 chunk 條號，並保留「第6-1條」這類共用函式會漏掉的前綴。"""
    return canon_article(_article_for_canon(article_id)) or article_id


def _append_article_part(article_id: str, part: str) -> str:
    """在既有條號後加項、款等層級，避免重正規化時遺失條號前綴。"""
    return _normalize_chunk_article(_article_for_canon(article_id) + part)


def find_pdftotext() -> str:
    """尋找系統中的 pdftotext 執行檔。"""
    exe = shutil.which("pdftotext")
    if exe:
        return exe
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        hits = glob.glob(str(Path(local_app) / "Microsoft" / "WinGet" / "Packages" / "**" / "pdftotext.exe"), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError("找不到 pdftotext，請先安裝 Poppler 並加入 PATH。")


def _clean_cell(cell: Optional[str]) -> str:
    if not cell:
        return ""
    s = unicodedata.normalize("NFKC", cell)
    s = s.replace("\uf0d8", "• ").replace("\uf0fc", "✓ ").replace("\uf06f", "☐ ")
    s = re.sub(r"\s*\n\s*", " ", s)
    return re.sub(r" {2,}", " ", s).strip()


def _extract_plumber_page(page: pdfplumber.page.Page, doc_id: str, page_no: int) -> str:
    """使用 pdfplumber 擷取表格型頁面或雙欄網頁版型。"""
    if doc_id == "SCH-ACAD-INFO-20261027" and page_no in (2, 3):
        cropped = page.crop((170, 0, page.width, page.height))
        return (cropped.extract_text() or "").strip()

    tables = page.extract_tables()
    if not tables:
        return (page.extract_text() or "").strip()

    lines: list[str] = []
    # 若為單頁申請表或對照表，保留表格前標題再輸出列資料
    raw_txt = (page.extract_text() or "").strip()
    if raw_txt:
        first_line = raw_txt.splitlines()[0].strip()
        if first_line and not any(first_line in _clean_cell(c) for t in tables for r in t for c in r):
            lines.append(first_line)

    for tbl in tables:
        for row in tbl:
            cells = [_clean_cell(c) for c in row]
            non_empty = [c for c in cells if c]
            if non_empty:
                lines.append(" | ".join(non_empty))
    return "\n".join(lines).strip()


def _extract_pdfplumber_document(pdf_path: Path, doc_id: str) -> str:
    """pdftotext 無法執行時以 pdfplumber 逐頁擷取，保留表格頁專用處理。"""
    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            if page_no in PLUMBER_TABLE_PAGES.get(doc_id, set()) or (
                doc_id == "SCH-ACAD-INFO-20261027" and page_no in (2, 3)
            ):
                text = _extract_plumber_page(page, doc_id, page_no)
            else:
                text = (page.extract_text() or "").strip()
            pages.append(text)
    return "\f".join(pages)


def extract_pdf_text(pdf_path: Path, doc_id: str, pdftotext_exe: str) -> str:
    """以 pdftotext -layout -enc UTF-8 為主，必要頁面改用 pdfplumber 或掃描檔備援。"""
    try:
        proc = subprocess.run(
            [pdftotext_exe, "-layout", "-enc", "UTF-8", str(pdf_path), "-"],
            capture_output=True,
            check=True,
        )
        txt = proc.stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.CalledProcessError):
        # 環境中的 Poppler 可能無法啟動或在 stdout 模式崩潰，改由 pdfplumber 擷取。
        txt = _extract_pdfplumber_document(pdf_path, doc_id)
        if len(re.sub(r"\s+", "", txt)) >= 20:
            return txt
        if doc_id in SCANNED_PDF_FALLBACK:
            return SCANNED_PDF_FALLBACK[doc_id]
        raise RuntimeError(f"pdftotext 與 pdfplumber 均無法抽取有效文字：{pdf_path}")
    non_ws = re.sub(r"\s+", "", txt)
    if len(non_ws) < 20:
        # 檢查 pdfplumber；若仍無文字代表為純掃描影像 PDF
        joined = _extract_pdfplumber_document(pdf_path, doc_id)
        if len(re.sub(r"\s+", "", joined)) >= 20:
            return joined
        if doc_id in SCANNED_PDF_FALLBACK:
            return SCANNED_PDF_FALLBACK[doc_id]
        return txt

    plumber_pages = PLUMBER_TABLE_PAGES.get(doc_id, set())
    if doc_id == "SCH-ACAD-INFO-20261027":
        plumber_pages = {2, 3}

    if not plumber_pages:
        return txt

    pages = txt.split("\f")
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        while len(pages) < total:
            pages.append("")
        for pno in sorted(plumber_pages):
            if 1 <= pno <= total:
                pages[pno - 1] = _extract_plumber_page(pdf.pages[pno - 1], doc_id, pno)
    return "\f".join(pages[:total])


def restore_line_breaks(doc_id: str, text: str) -> str:
    """補回官方檔案漏掉的換行；找不到或出現多次就報錯，避免默默切錯。"""
    for heading in MISSING_LINE_BREAKS.get(doc_id, ()):
        if text.count(heading) != 1:
            raise ValueError(f"{doc_id} 應恰有一處「{heading}」，請重新核對原始檔")
        text = re.sub(rf"(?<=\S)[ \t]*{re.escape(heading)}", f"\n{heading}", text)
    return text


def extract_odt_text(odt_path: Path) -> str:
    """使用 odfpy 依文件順序讀取 .odt 段落、標題與表格內容。"""
    doc = load_odt(str(odt_path))
    lines: list[str] = []

    def walk(node) -> None:
        tag = getattr(node, "tagName", None)
        if tag in ("text:p", "text:h"):
            t = teletype.extractText(node).strip()
            if t:
                lines.append(t)
            return
        if tag == "table:table-row":
            row_cells: list[str] = []
            for cell in getattr(node, "childNodes", []):
                if getattr(cell, "tagName", None) == "table:table-cell":
                    cell_text = " ".join(
                        teletype.extractText(ch).strip()
                        for ch in getattr(cell, "childNodes", [])
                        if teletype.extractText(ch).strip()
                    )
                    if cell_text:
                        row_cells.append(cell_text)
            if row_cells:
                lines.append(" | ".join(row_cells))
            return
        for ch in getattr(node, "childNodes", []):
            walk(ch)

    walk(doc.text)
    return "\n".join(lines)


def _strip_noise(text: str) -> str:
    """移除列印網址頁首頁尾與單獨頁碼行，並做 NFKC 正規化。"""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\uf0d8", "• ").replace("\uf0fc", "✓ ").replace("\uf06f", "☐ ")
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        if re.match(r"^https?://(edu\.law\.moe\.gov\.tw|academic\.fju\.edu\.tw)/\S+\s+\d+/\d+$", line):
            continue
        if re.match(r"^\d{4}/\d{1,2}/\d{1,2}\s+(上午|下午)\d{1,2}:\d{2}\s+.*$", line):
            continue
        if re.match(r"^Copyright\s*©.*Fu Jen Catholic University$", line):
            continue
        if re.match(r"^[0-9ivxIVX]{1,4}$", line):
            # 僅略過獨立的純數字頁碼行
            continue
        # 壓縮版面造成的過寬空白，保留單一空白
        line = re.sub(r"[ \t]{2,}", " ", line)
        cleaned_lines.append(line)
    out = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def _join_wrapped_lines(block: str) -> str:
    """將條文內部因 PDF 版面折行的中文斷行合併，保留條／項／款邊界換行。"""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return ""
    merged: list[str] = []
    item_start = re.compile(
        rf"^(?:第\s*{_CN_NUM}\s*(?:條|點)(?:\s*之\s*{_CN_NUM})?|{_CN_NUM}、|[（(]{_CN_NUM}[）)]|\d+\.|Q\d+[：:]|[①②③④⑤⑥⑦⑧⑨⑩]|•)"
    )
    for ln in lines:
        if not merged:
            merged.append(ln)
        elif item_start.match(ln):
            merged.append(ln)
        else:
            prev = merged[-1]
            # 若前後皆為 ASCII/英數字則留空格，中文接續則直接合併
            if prev[-1].isascii() and prev[-1].isalnum() and ln[0].isascii() and ln[0].isalnum():
                merged[-1] = prev + " " + ln
            else:
                merged[-1] = prev + ln
    return "\n".join(merged)


def _split_oversized_article(
    doc: Document,
    article_id: str,
    body: str,
    use_paren_kuan: bool,
) -> list[tuple[str, str]]:
    """若單條超過 MAX_ARTICLE_CHARS，先依項、再依款切分，回傳 [(article_id, text)]。"""
    cleaned = _join_wrapped_lines(body)
    if len(cleaned) <= MAX_ARTICLE_CHARS:
        return [(article_id, cleaned)]

    lines = cleaned.splitlines()
    header = lines[0]
    rest = "\n".join(lines[1:]).strip()
    if not rest:
        return [(article_id, cleaned)]

    kuan_re = _KUAN_PAREN_RE if use_paren_kuan else _KUAN_ENUM_RE

    # 依第一層結構（項或款）嘗試拆塊
    if use_paren_kuan:
        # 要點／合約常見「一、標題\n(一)... (二)...」
        sub_parts = [p.strip() for p in kuan_re.split(rest) if p and p.strip()]
        # re.split 含捕獲群組會交錯回傳編號與內容，改用 finditer 切
        matches = list(kuan_re.finditer(rest))
        if len(matches) >= 2:
            out: list[tuple[str, str]] = []
            preamble = rest[: matches[0].start()].strip()
            for idx, m in enumerate(matches):
                start = m.start()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(rest)
                part_txt = rest[start:end].strip()
                k_num = cn2int(m.group(1))
                sub_art = _append_article_part(article_id, f"第{k_num}款")
                prefix = f"{header}\n{preamble}" if idx == 0 and preamble else header
                out.append((sub_art, f"{prefix}\n{part_txt}".strip()))
            return out
        return [(article_id, cleaned)]

    # 條文型（如 MOE-LAW-COOP 第4、5、6、6-1、6-2 條）：以「項」與「款(一、二、...)」切
    # 將連續屬於同一項的序文與「一、二、...」分組
    paragraphs: list[str] = []
    cur_buf: list[str] = []
    in_enum = False
    for ln in rest.splitlines():
        is_enum = bool(re.match(rf"^{_CN_NUM}、", ln))
        if not is_enum and in_enum and cur_buf:
            paragraphs.append("\n".join(cur_buf))
            cur_buf = [ln]
            in_enum = False
        else:
            cur_buf.append(ln)
            if is_enum:
                in_enum = True
    if cur_buf:
        paragraphs.append("\n".join(cur_buf))

    if len(paragraphs) <= 1:
        # 只有一項但字數超過上限：改依款（一、二、...）切開
        matches = list(_KUAN_ENUM_RE.finditer(rest))
        if len(matches) >= 2:
            out = []
            lead = rest[: matches[0].start()].strip()
            item_no = 1
            previous_clause = 0
            for idx, m in enumerate(matches):
                start = m.start()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(rest)
                part_txt = rest[start:end].strip()
                k_num = cn2int(m.group(1))
                # 同一條文可能在新項重新由「一、」編號；重置時遞增項次。
                if k_num == 1 and previous_clause > 1:
                    item_no += 1
                sub_art = _append_article_part(article_id, f"第{item_no}項第{k_num}款")
                txt_piece = f"{header} {lead}\n{part_txt}".strip() if lead else f"{header}\n{part_txt}".strip()
                out.append((sub_art, txt_piece))
                previous_clause = k_num
            return out
        return [(article_id, cleaned)]

    out = []
    for p_idx, para in enumerate(paragraphs, start=1):
        para_art = _append_article_part(article_id, f"第{p_idx}項")
        para_full = f"{header}\n{para}".strip()
        if len(para_full) <= MAX_ARTICLE_CHARS:
            out.append((para_art, para_full))
        else:
            matches = list(_KUAN_ENUM_RE.finditer(para))
            if len(matches) >= 2:
                lead = para[: matches[0].start()].strip()
                for idx, m in enumerate(matches):
                    start = m.start()
                    end = matches[idx + 1].start() if idx + 1 < len(matches) else len(para)
                    part_txt = para[start:end].strip()
                    k_num = cn2int(m.group(1))
                    sub_art = _append_article_part(article_id, f"第{p_idx}項第{k_num}款")
                    txt_piece = f"{header} {lead}\n{part_txt}".strip() if lead else f"{header}\n{part_txt}".strip()
                    out.append((sub_art, txt_piece))
            else:
                out.append((para_art, para_full))
    return out


def _split_long_page_text(text: str, max_chars: int = MAX_PAGE_CHARS) -> list[str]:
    """過長的非條文頁面依段落或項目邊界切為合理長度，維持同頁碼 cite。"""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    paragraphs = [p.strip() for p in re.split(r"\n(?=[一二三四五六七八九十]+、|\([一二三四五六七八九十]+\)|Q[：:]|[①②③④⑤⑥⑦⑧⑨⑩]|\n)", text) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [ln.strip() for ln in text.splitlines() if ln.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for p in paragraphs:
        if cur and cur_len + len(p) + 1 > max_chars:
            chunks.append("\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def _chunk_legislative_reason(doc: Document, raw_text: str) -> list[tuple[str, Optional[int], str]]:
    """立法理由文件：第1頁總說明依頁切，第2～10頁對照表依修正條號彙整切塊。"""
    pages = raw_text.split("\f")
    results: list[tuple[str, Optional[int], str]] = []
    if pages:
        p1 = _join_wrapped_lines(_strip_noise(pages[0]))
        if p1:
            for piece in _split_long_page_text(p1, max_chars=700):
                results.append(("", 1, piece))

    article_order: list[str] = []
    article_buf: dict[str, list[str]] = {}
    cur_art: Optional[str] = None
    art_head_re = re.compile(rf"^(第\s*{_CN_NUM}\s*條(?:\s*之\s*{_CN_NUM})?)")
    for pg in pages[1:]:
        cleaned_pg = _strip_noise(pg)
        for line in cleaned_pg.splitlines():
            line = line.strip()
            if not line or line == "修正條文 | 現行條文 | 說明":
                continue
            m = art_head_re.match(line)
            if m:
                cur_art = canon_article(m.group(1))
                if cur_art not in article_buf:
                    article_order.append(cur_art)
                    article_buf[cur_art] = []
            if cur_art:
                article_buf[cur_art].append(line)

    for art in article_order:
        merged = "\n".join(article_buf[art])
        for piece in _split_long_page_text(merged, max_chars=700):
            results.append((art, None, piece))
    return results


def chunk_document(doc: Document, raw_text: str) -> list[Chunk]:
    """依文件結構將純文字切成 Chunk 清單。"""
    doc_id = doc.doc_id
    items: list[tuple[str, Optional[int], str]] = []  # (article_id, page, text)

    if doc_id == "MOE-LAW-COOP-REASON-20250623":
        items = _chunk_legislative_reason(doc, raw_text)

    elif doc_id in ARTICLE_CHINESE_DOCS:
        cleaned = _strip_noise(raw_text.replace("\f", "\n"))
        matches = list(_ART_BOUNDARY_RE.finditer(cleaned))
        for idx, m in enumerate(matches):
            start = m.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
            block = cleaned[start:end].strip()
            # 去除最尾端單純的簽署欄（僅合約第14條之後）
            if doc_id in ("SCH-CONTRACT-EMP-20261206", "SCH-CONTRACT-NONEMP-20261206") and "立合約書人" in block:
                block = block.split("立合約書人")[0].strip()
            if not block:
                continue
            first_line = block.splitlines()[0]
            art = canon_article(first_line)
            if not art:
                continue
            for sub_art, sub_txt in _split_oversized_article(doc, art, block, use_paren_kuan=False):
                items.append((sub_art, None, sub_txt))

    elif doc_id in TOP_NUMERAL_TO_UNIT:
        unit = TOP_NUMERAL_TO_UNIT[doc_id]
        cleaned = _strip_noise(raw_text.replace("\f", "\n"))
        # 合約前段「一、甲方之職責…」出現在說明段後，先定位第一個「一、」
        matches = list(_TOP_NUMERAL_RE.finditer(cleaned))
        # 過濾掉條文內文偶發的句中匹配，只保留依序遞增的頂層條號
        expected_n = 1
        top_matches: list[re.Match[str]] = []
        for m in matches:
            try:
                val = cn2int(m.group(1))
            except ValueError:
                continue
            if val == expected_n:
                top_matches.append(m)
                expected_n += 1
        for idx, m in enumerate(top_matches):
            start = m.start()
            end = top_matches[idx + 1].start() if idx + 1 < len(top_matches) else len(cleaned)
            block = cleaned[start:end].strip()
            if doc_id.startswith("MOE-CONTRACT-") and "立合約書人" in block:
                block = block.split("立合約書人")[0].strip()
            art = canon_article(f"第{cn2int(m.group(1))}{unit}")
            for sub_art, sub_txt in _split_oversized_article(doc, art, block, use_paren_kuan=True):
                items.append((sub_art, None, sub_txt))

    elif doc_id == "MOE-FAQ-REVIEW-V3-20231228":
        cleaned = _strip_noise(raw_text.replace("\f", "\n"))
        matches = list(_FAQ_Q_RE.finditer(cleaned))
        for idx, m in enumerate(matches):
            start = m.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
            block = _join_wrapped_lines(cleaned[start:end].strip())
            q_id = f"Q{m.group(1)}"
            items.append((q_id, None, block))

    else:
        # 非條文型（簡報、手冊、表單、注意事項、函文、審查指標、教務處資訊）依頁切塊
        pages = raw_text.split("\f")
        for pno, pg in enumerate(pages, start=1):
            cleaned_pg = _join_wrapped_lines(_strip_noise(pg))
            if not cleaned_pg or len(re.sub(r"\s+", "", cleaned_pg)) < 5:
                continue
            for piece in _split_long_page_text(cleaned_pg):
                items.append(("", pno, piece))

    chunks: list[Chunk] = []
    for seq, (art, page, text) in enumerate(items, start=1):
        norm_art = _normalize_chunk_article(art) if (art and not re.match(r"^Q\d+$", art)) else art
        cite = make_cite(doc_id, article_id=_article_for_canon(norm_art), page=page)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{seq}",
                doc_id=doc_id,
                doc_name=doc.doc_name,
                level=doc.level,
                date=doc.date,
                status=doc.status,
                article_id=norm_art,
                cite=cite,
                page=page,
                text=text,
            )
        )
    return chunks


def build_documents_csv(only_ids: Optional[set[str]] = None) -> list[Document]:
    """由 documents.seed.csv 產生經核對的 data/meta/documents.csv。"""
    DOCS_CSV.parent.mkdir(parents=True, exist_ok=True)
    docs: list[Document] = []
    with SEED_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    fieldnames = ["doc_id", "doc_name", "level", "issuer", "date", "status",
                  "applies_to", "source_file", "url", "supersedes", "duplicate_of", "note"]

    out_rows: list[dict[str, str]] = []
    for r in rows:
        if only_ids and r["doc_id"] not in only_ids:
            continue
        note = META_NOTE_OVERRIDES.get(r["doc_id"], r["note"])
        doc = Document(
            doc_id=r["doc_id"],
            doc_name=r["doc_name"],
            level=Level(r["level"]),
            issuer=r["issuer"],
            date=r["date"],
            status=DocStatus(r["status"]),
            applies_to=r["applies_to"],
            source_file=r["source_file"],
            url=r["url"],
            supersedes=[x for x in r["supersedes"].split(";") if x],
            duplicate_of=r["duplicate_of"] or None,
            note=note,
        )
        docs.append(doc)
        out_rows.append({
            "doc_id": doc.doc_id,
            "doc_name": doc.doc_name,
            "level": doc.level.value,
            "issuer": doc.issuer,
            "date": doc.date,
            "status": doc.status.value,
            "applies_to": doc.applies_to,
            "source_file": doc.source_file,
            "url": doc.url,
            "supersedes": ";".join(doc.supersedes),
            "duplicate_of": doc.duplicate_of or "",
            "note": doc.note,
        })

    with DOCS_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    return docs


def format_embedding_input(chunk: Chunk) -> str:
    """加上標頭「【文件名 條號】」再做 embedding，避免適用範圍脫落。"""
    loc = chunk.article_id or (f"p{chunk.page}" if chunk.page is not None else "")
    header = f"【{chunk.doc_name} {loc}】".strip()
    return f"{header}\n{chunk.text}"


def build_all(only_ids: Optional[set[str]] = None) -> None:
    """從頭重建文件登錄表、純文字檔、切塊與向量索引。"""
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    docs = build_documents_csv(only_ids=only_ids)
    raw_map = {p.name: p for p in RAW_DIR.rglob("*") if p.is_file()}
    pdftotext_exe = find_pdftotext()

    all_chunks: list[Chunk] = []
    for doc in docs:
        src = raw_map.get(doc.source_file)
        if src is None:
            raise FileNotFoundError(f"找不到原始檔案：{doc.source_file}（預期位於 {RAW_DIR}）")

        if src.suffix.lower() == ".pdf":
            raw_text = extract_pdf_text(src, doc.doc_id, pdftotext_exe)
        elif src.suffix.lower() == ".odt":
            raw_text = extract_odt_text(src)
        else:
            raise ValueError(f"不支援的檔案格式：{src}")

        raw_text = restore_line_breaks(doc.doc_id, raw_text)
        (TEXT_DIR / f"{doc.doc_id}.txt").write_text(raw_text, encoding="utf-8")
        doc_chunks = chunk_document(doc, raw_text)
        all_chunks.extend(doc_chunks)
        print(f"[build_corpus] {doc.doc_id}: {len(doc_chunks)} chunks")

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(ch.model_dump_json() + "\n")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL_NAME)
    texts = [format_embedding_input(ch) for ch in all_chunks]
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True, batch_size=32)
    emb = np.asarray(emb, dtype=np.float32)
    np.save(EMB_PATH, emb)

    meta = {
        "model_name": EMBED_MODEL_NAME,
        "normalize_embeddings": True,
        "num_documents": len(docs),
        "num_chunks": len(all_chunks),
        "embedding_dim": int(emb.shape[1]) if emb.ndim == 2 and len(emb) > 0 else 0,
    }
    INDEX_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build_corpus] 完成：{len(docs)} 份文件、{len(all_chunks)} 個切塊，shape={emb.shape}")


def main() -> None:
    """CLI 入口。"""
    parser = argparse.ArgumentParser(description="重建 L0 規章庫與向量索引")
    parser.add_argument("--doc-ids", nargs="*", help="僅建置指定的 doc_id（省略則處理全部 22 份）")
    args = parser.parse_args()
    only = set(args.doc_ids) if args.doc_ids else None
    build_all(only_ids=only)


if __name__ == "__main__":
    main()
