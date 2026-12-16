"""在代理之間只傳遞符合契約格式的引用。"""

import re
import unicodedata
from collections.abc import Collection, Iterable

from common.textnorm import canon_article, make_cite, normalize, parse_cite


_DOC_ID = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
_NUMBER = r"[0-9一二三四五六七八九十百零〇兩]+"
_ARTICLE = re.compile(rf"(?:第{_NUMBER}(?:-{_NUMBER})?[條點項款目](?:之{_NUMBER})?)+")
_OTHER_LOCATION = re.compile(r"[pQ][0-9]+")


def clean_cites(cites: Iterable[str], doc_ids: Collection[str]) -> tuple[list[str], bool]:
    """回傳去重的合法引用與是否有遭拒的引用，供裁決分辨缺漏與格式錯誤。"""
    clean = dict.fromkeys(_canonical_cite(cite, doc_ids) for cite in cites)
    rejected = None in clean
    clean.pop(None, None)
    return list(clean), rejected


def _canonical_cite(cite: str, doc_ids: Collection[str]) -> str | None:
    doc_id, location = parse_cite(unicodedata.normalize("NFKC", cite).strip())
    doc_id = doc_id.strip()
    if not _DOC_ID.fullmatch(doc_id) or doc_id not in doc_ids:
        return None
    location = normalize(location)
    if _OTHER_LOCATION.fullmatch(location):
        return make_cite(doc_id, location)
    if not _ARTICLE.fullmatch(location):
        return None
    try:
        article = canon_article(location)
    except ValueError:
        return None
    return make_cite(doc_id, article) if article else None
