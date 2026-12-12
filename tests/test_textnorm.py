"""驗證條號正規化及引用格式。"""

import pytest

from common.textnorm import canon_article, make_cite


@pytest.mark.parametrize(("source", "expected"), [
    ("第六條之一第一項第三款", "第6-1條第1項第3款"),
    ("第6-1條第1項第3款", "第6-1條第1項第3款"),
    ("第 六 條之一 第一項第三款", "第6-1條第1項第3款"),
    ("第6條之1", "第6-1條"),
    ("第四點第二款", "第4點第2款"),
    ("第4點", "第4點"),
])
def test_canon_article_is_idempotent(source, expected):
    """正規化一次及兩次都得到指定條號。"""
    once = canon_article(source)
    assert once == expected
    assert canon_article(once) == expected


def test_make_cite_preserves_canonical_subarticle():
    """組合引用時保留已正規化的子條號。"""
    assert make_cite("X", "第6-1條第1項第3款") == "X:第6-1條第1項第3款"
