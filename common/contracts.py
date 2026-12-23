"""
全組共用的資料介面（介面合約）。

規則：
1. 這個檔案只由全組一起修改。任何人要改欄位，先在群組提出，確認後由 F 改並通知大家。
2. 模組之間交換的資料一律用這裡定義的 model，不要自己另外定義同名欄位。
3. 所有 model 都可以用 Model.model_validate(dict) 驗證、用 .model_dump() 轉回 dict／JSON。

名詞對照：
  cite        條號引用，格式固定為 "<doc_id>:<article_id>"，例："SCH-IMPL-20250501:第4點第2款"
  article_id  條號，一律用 common.textnorm.canon_article() 正規化（阿拉伯數字、無空白）
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ───────────────────────── 列舉 ─────────────────────────

class Level(str, Enum):
    """規章層級（由高到低）。"""
    MOE_LAW = "MOE_LAW"        # 部令：專科以上學校產學合作實施辦法
    MOE_GUIDE = "MOE_GUIDE"    # 教育部函釋、參考手冊、契約書範本、審查指標、說明會簡報
    SCHOOL = "SCHOOL"          # 輔仁大學校級規定（要點、設置辦法、合約範本、教務處資訊）
    DEPT = "DEPT"              # 資管系系級規定（實施辦法、手冊、注意事項）


LEVEL_RANK = {Level.MOE_LAW: 4, Level.MOE_GUIDE: 3, Level.SCHOOL: 2, Level.DEPT: 1}


class DocStatus(str, Enum):
    CURRENT = "current"        # 現行
    AMENDED = "amended"        # 已修正／已被取代
    UNVERIFIED = "unverified"  # 效力待確認（例如查無修正或廢止紀錄的舊系規）


class Verdict(str, Enum):
    PASS = "PASS"                  # 符合
    FAIL = "FAIL"                  # 不符合
    INSUFFICIENT = "INSUFFICIENT"  # 證據不足（待補件）
    DISPUTED = "DISPUTED"          # 有爭議（轉人工）


class ItemType(str, Enum):
    THRESHOLD = "THRESHOLD"          # 門檻計算題：可用程式算（時數、天數、工資）
    APPLICABILITY = "APPLICABILITY"  # 適用規章／版本題
    RULE_TEXT = "RULE_TEXT"          # 條文判讀題（例：保險責任、機構資格）
    DOCUMENT = "DOCUMENT"            # 文件齊備題
    FACT = "FACT"                    # 事實認定題（例：是否實質僱傭）→ 有疑義一律轉人工


class DiffType(str, Enum):
    ARTICLE = "ARTICLE"  # 引用條號不同
    VERSION = "VERSION"  # 引用版本不同
    VALUE = "VALUE"      # 數值不同
    FACT = "FACT"        # 事實解讀不同


class ErrorType(str, Enum):
    NONE = "NONE"
    INCOMPLETE = "INCOMPLETE"              # 沒有判定、沒有條號、沒回應衝突清單
    WRONG_ARTICLE = "WRONG_ARTICLE"        # 條號不支持判定
    OUTDATED_ARTICLE = "OUTDATED_ARTICLE"  # 引用已修正或效力待確認的條號
    WRONG_VALUE = "WRONG_VALUE"            # 數值或計算錯
    WRONG_SCOPE = "WRONG_SCOPE"            # 規定的適用對象不是這個學生
    FACT_MISREAD = "FACT_MISREAD"          # 事實解讀有誤或證據不足以支持


class Confidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


# ───────────────────────── 要件目錄 ─────────────────────────
# item_id 全組統一。要新增要件，在群組提出後加在這裡。
# 每個要件的「判定邏輯與依據條號」由 B 寫在 data/rules/rules.yaml。

ITEM_CATALOG: dict[str, dict] = {
    "R_APPLICABLE_RULES":  {"type": ItemType.APPLICABILITY, "desc": "本案適用哪些規章與版本"},
    "R_HOURS_PER_CREDIT":  {"type": ItemType.THRESHOLD, "desc": "每一學分實習時數至多 80 小時"},
    "R_HOURS_PER_TERM":    {"type": ItemType.THRESHOLD, "desc": "單一學期實習時數不超過 720 小時"},
    "R_DAILY_WEEKLY":      {"type": ItemType.THRESHOLD, "desc": "每日不超過 8 小時、每週不超過 40 小時"},
    "R_DEPT_SCHEDULE":     {"type": ItemType.THRESHOLD, "desc": "系級：課別、學分、期間與每週天數（例：大四下 4 學分、每週不低於 3.5 天）"},
    "R_FOREIGN_HOURS":     {"type": ItemType.THRESHOLD, "desc": "境外生僱傭型實習每週工時以 20 小時為限"},
    "R_INSURANCE":         {"type": ItemType.RULE_TEXT, "desc": "保險：團體意外／傷害保險；僱傭型另含勞健保、勞退"},
    "R_ORG_QUALIFICATION": {"type": ItemType.RULE_TEXT, "desc": "合作機構條件（依法設立、近二年無重大職災或違反勞動法規、非派遣業）"},
    "R_CONTRACT":          {"type": ItemType.DOCUMENT, "desc": "已簽實習合約，且載明必要事項"},
    "R_EMPLOYMENT_NATURE": {"type": ItemType.FACT, "desc": "契約類型（僱傭／非僱傭）與實際工作內容是否一致"},
}


# ───────────────────────── L0：文件與切塊（A 產出）─────────────────────────

class Document(BaseModel):
    """data/meta/documents.csv 的一列。"""
    doc_id: str                      # 例："SCH-IMPL-20250501"、"DEPT-IMPL-20141008"
    doc_name: str
    level: Level
    issuer: str                      # 發布機關，例："教育部"、"輔仁大學"、"輔大資管系"
    date: str                        # YYYY-MM-DD，取檔名日期或文件內通過日期
    status: DocStatus
    applies_to: str = ""             # 適用對象，例："全校學生校外實習課程"
    source_file: str                 # 原始檔名
    url: str = ""
    supersedes: list[str] = []       # 這份文件取代了哪些 doc_id
    duplicate_of: Optional[str] = None  # 內容與哪份文件完全相同（例：手冊第 3～7 頁＝實施辦法）
    note: str = ""


class Chunk(BaseModel):
    """data/corpus/chunks.jsonl 的一行。"""
    chunk_id: str                    # "<doc_id>#<序號>"
    doc_id: str
    doc_name: str
    level: Level
    date: str
    status: DocStatus
    article_id: str = ""             # canon_article() 後的條號；無條號（表格、簡報）留空
    cite: str = ""                   # "<doc_id>:<article_id>"；無條號時為 "<doc_id>:p<頁碼>"
    page: Optional[int] = None
    text: str


class SearchHit(Chunk):
    rank: int
    score: float


# ───────────────────────── L1：案件檔（C 產出）─────────────────────────

class Student(BaseModel):
    dept: str = "資訊管理學系"
    program: Literal["學士", "碩士", "碩士在職專班", "其他"] = "學士"
    grade: Optional[int] = None
    admission_year: Optional[int] = None   # 入學學年（民國年）
    is_foreign: bool = False               # 境外生


class Internship(BaseModel):
    course_type: Literal["domestic", "overseas"] = "domestic"
    academic_year: Optional[int] = None    # 實習學年（民國年）
    semester: Optional[Literal["上", "下", "暑"]] = None
    credits: Optional[float] = None
    hours: Optional[float] = None          # 總時數
    weeks: Optional[float] = None
    days_per_week: Optional[float] = None
    hours_per_day: Optional[float] = None
    hours_per_week: Optional[float] = None
    org_name: str = ""
    org_eval_year: Optional[int] = None    # 沿用的機構評估是哪一學年做的（民國年）；沒寫明 ＝ None
    employment: Literal["employment", "non_employment", "unknown"] = "unknown"
    job_description: str = ""
    facts: list[str] = []                  # 申請書中可檢驗的事實，逐條一句


class CaseItem(BaseModel):
    item_id: str                           # 必須是 ITEM_CATALOG 的 key
    type: ItemType
    question: str = ""


class Case(BaseModel):
    case_id: str
    student: Student
    internship: Internship
    attachments: list[Literal["CONTRACT", "INSURANCE_PROOF", "INTERN_PLAN",
                              "ORG_APPLICATION", "PARENT_CONSENT", "OTHER"]] = []
    items: list[CaseItem]
    raw_text: str = ""


class ScopeResult(BaseModel):
    in_scope: bool
    out_of_scope_questions: list[str] = []
    reason: str = ""


# ───────────────────────── L2 與工具（B 產出）─────────────────────────

class RuleCheckResult(BaseModel):
    item_id: str
    applicable: bool                       # 這條規則對本案適不適用
    passed: Optional[bool] = None          # None ＝ 資料不足、算不出來
    formula: str = ""                      # 例："600 > 80 × 6 = 480"
    cites: list[str] = []
    missing_fields: list[str] = []         # 算不出來時缺哪些案件欄位
    missing_docs: list[str] = []           # DOCUMENT 題缺哪些附件；其他題為須補的資料說明


class ResolveResult(BaseModel):
    applicable_doc_ids: list[str]
    excluded: list[dict] = []              # [{"doc_id": ..., "reason": ...}]


class Conflict(BaseModel):
    conflict_id: str                       # "C1"、"C2"…
    topic: str                             # 例："實習保險費用與責任"
    item_ids: list[str]
    cites: list[str]                       # 互相衝突的條號，至少兩個
    summary: str


class PrecedenceResult(BaseModel):
    cites: list[str]
    preferred: Optional[str] = None        # 採用哪一條；None ＝ 系統不自行選擇
    basis: Literal["DEPT_FIRST", "HIGHER_LEVEL", "NEWER_VERSION", "NONE"]
    status: Literal["resolved", "needs_human"]
    note: str = ""


class CitationCheck(BaseModel):
    cite: str
    exists: bool
    exact_exists: bool = False              # 完整條號及其子項目均存在
    parent_exists: bool = False             # 僅父條號存在，子項目未能確認
    status: Optional[DocStatus] = None
    level: Optional[Level] = None
    excerpt: str = ""                      # 該條前 200 字


# ───────────────────────── L3：代理輸出（D、E 產出）─────────────────────────

class Claim(BaseModel):
    item_id: str
    verdict: Verdict
    cites: list[str]
    key_facts: list[str] = []              # 引用的案件事實，不可放規章原文
    reasoning: str = ""                    # 三句以內


class ExecOutput(BaseModel):
    claims: list[Claim]
    conflict_responses: dict[str, str] = {}  # conflict_id → 如何處理
    snippet_ids: list[str] = []            # 檢索到的 chunk_id（存進 State，查核看不到）


class Review(BaseModel):
    item_id: str
    agrees: bool                           # 是否同意執行代理的判定
    verdict: Verdict                       # 查核代理自己的判定
    cites: list[str]
    error_type: ErrorType = ErrorType.NONE
    feedback: str = ""                     # 給裁決的一句話說明
    added_cites: list[str] = []            # 查核代理補上、執行代理沒引用的條號
    open_facts: list[str] = []             # 查核代理認為不符或待確認的案件事實，第二輪必須回應
    judged: bool = True                    # 查核模型有沒有給出判定；False＝只做了程式查核，判定沿用執行代理，不能當成查過


class CheckQuery(BaseModel):
    """查核代理發出的一筆檢索查詢。取回的證據編號由 F 在工具外層記錄，E 不必回傳。"""
    item_id: str
    query: str                             # 實際傳給 regs_search_full 的原文
    source: Literal["llm", "program"]      # llm＝查核代理自行產生；program＝程式備援


class CheckOutput(BaseModel):
    reviews: list[Review]
    completeness_ok: bool                  # 第一層：執行代理主張是否完整
    snippet_ids: list[str] = []
    # True: search succeeded, including no hits. False: search failed.
    # None: search was skipped or its status is unknown.
    search_ok: bool | None = None
    # 依實際執行順序列出。空清單＝舊版 E 未回報，紀錄會標「未回報」，不影響裁決。
    queries: list[CheckQuery] = []


class ClaimSummary(BaseModel):
    """查核代理看得到的執行代理主張：只有判定與條號，沒有理由與原文。"""
    item_id: str
    verdict: Verdict
    cites: list[str]


class ExecView(BaseModel):
    """F 交給執行代理的輸入（執行代理只看得到這些）。"""
    case: Case
    applicable_doc_ids: list[str]
    conflicts: list[Conflict] = []
    rule_results: list[RuleCheckResult] = []


class DisputeCard(BaseModel):
    item_id: str
    exec_verdict: Verdict
    exec_cites: list[str]
    check_verdict: Verdict
    check_cites: list[str]
    diff_type: DiffType
    round: int                             # 1 或 2
    open_facts: list[str] = []             # 抄自 Review.open_facts；只有查核代理自己的疑點，沒有執行代理的內容


class CheckView(BaseModel):
    """F 交給查核代理的輸入。注意：沒有執行代理的原文片段、理由、key_facts。"""
    case: Case
    applicable_doc_ids: list[str]
    conflicts: list[Conflict] = []
    rule_results: list[RuleCheckResult] = []
    exec_claims: list[ClaimSummary]
    dispute_cards: list[DisputeCard] = []   # 第二輪才有
    round: int = 1


# ───────────────────────── L3c／L4：最終結果（F 產出、C 呈現）─────────────────────────

class FinalItem(BaseModel):
    item_id: str
    verdict: Verdict
    confidence: Confidence
    cites: list[str]
    reason: str
    missing_docs: list[str] = []
    missing_fields: list[str] = []         # 缺少的案件欄位，欄位名同 Internship，例："credits"、"hours"
    dispute: Optional[DisputeCard] = None


class FinalReport(BaseModel):
    case_id: str
    overall: Verdict
    preliminary: bool = True               # 系統結果一律是初步判定
    items: list[FinalItem]
    missing_docs: list[str] = []
    missing_fields: list[str] = []         # 各要件缺少欄位的聯集，供待補件清單使用
    human_review_items: list[str] = []


class LogEntry(BaseModel):
    ts: float
    node: str                              # 例："L2.rule_resolve"、"L3a.executor"
    tool: str = ""
    input_summary: str = ""
    output_summary: str = ""
    sec: float = 0.0
    llm_calls: int = 0
    note: str = ""                         # 轉人工原因等
