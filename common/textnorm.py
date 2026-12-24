"""文字正規化與條號工具。全組共用，不要各自另寫一份。"""
from __future__ import annotations

import re
import unicodedata

_CN = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
       "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = ("條", "點", "項", "款", "目")


def normalize(s: str) -> str:
    """NFKC 正規化並壓掉所有空白（沿用 HW1／HW2 的做法）。

    NFKC：PDF 偶爾把字對到 CJK 相容表意文字區，字形相同但比對不中。
    """
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


def cn2int(s: str) -> int:
    """中文或阿拉伯數字轉整數，支援 1～999。例：'十一'→11、'二十'→20、'一百零二'→102。"""
    s = s.strip()
    if s.isdigit():
        return int(s)
    total, cur = 0, 0
    for ch in s:
        if ch in _CN:
            cur = _CN[ch]
        elif ch == "十":
            total += (cur or 1) * 10
            cur = 0
        elif ch == "百":
            total += (cur or 1) * 100
            cur = 0
        else:
            raise ValueError(f"無法解析的數字：{s}")
    return total + cur


_NUMBER = r"[0-9一二三四五六七八九十百零〇兩]+"
_PART = re.compile(
    rf"第({_NUMBER})(?:-({_NUMBER}))?(條|點|項|款|目)(?:之({_NUMBER}))?"
)


def canon_article(s: str) -> str:
    """把條號正規化成固定寫法。

    '第 六 條之一 第一項第三款' → '第6-1條第1項第3款'
    '第6-1條第1項第3款'        → '第6-1條第1項第3款'
    '第四點第二款'             → '第4點第2款'
    找不到條號時回傳空字串。
    """
    t = normalize(s)
    out = []
    for num, dashed_sub, unit, suffix_sub in _PART.findall(t):
        n = str(cn2int(num))
        sub = dashed_sub or suffix_sub
        if sub:
            n += f"-{cn2int(sub)}"
        out.append(f"第{n}{unit}")
    return "".join(out)


def make_cite(doc_id: str, article_id: str = "", page: int | None = None) -> str:
    """組 cite 字串。有條號用條號，沒有就用頁碼。"""
    if article_id:
        return f"{doc_id}:{canon_article(article_id) or article_id}"
    if page is not None:
        return f"{doc_id}:p{page}"
    return f"{doc_id}:"


def parse_cite(cite: str) -> tuple[str, str]:
    """'SCH-IMPL-20260423:第4點第2款' → ('SCH-IMPL-20260423', '第4點第2款')"""
    doc_id, _, art = cite.partition(":")
    return doc_id, art


def cite_matches(cited: str, available: str) -> bool:
    """cited 是否指向 available 或其下層。

    'X:第9點' 對 'X:第9點第1款' → True（引用上層條號，視為涵蓋）
    'X:第9點第1款' 對 'X:第9點'  → True（chunk 以點為單位切，款在其中）
    """
    d1, a1 = parse_cite(cited)
    d2, a2 = parse_cite(available)
    if d1 != d2:
        return False
    return a1 == a2 or a1.startswith(a2) or a2.startswith(a1)
