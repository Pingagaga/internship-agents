"""A：規章檢索（公開介面，簽名不可改）。實作細節見 PROMPTS 的 A 段。"""
from common.contracts import Chunk, Document, SearchHit


def load_documents() -> list[Document]:
    """讀 data/meta/documents.csv。"""
    raise NotImplementedError


def load_chunks() -> list[Chunk]:
    """讀 data/corpus/chunks.jsonl。"""
    raise NotImplementedError


def regs_search(query: str, doc_ids: list[str], k: int = 5) -> list[SearchHit]:
    """只在 doc_ids 內檢索（給執行代理）。"""
    raise NotImplementedError


def regs_search_full(query: str, k: int = 5) -> list[SearchHit]:
    """全語料檢索，含舊版與效力待確認的文件（給查核代理）。"""
    raise NotImplementedError


def get_chunks_by_cite(cite: str) -> list[Chunk]:
    """依 cite 取回切塊（用 common.textnorm.cite_matches 比對）。B 的 citation_verify 會用。"""
    raise NotImplementedError
