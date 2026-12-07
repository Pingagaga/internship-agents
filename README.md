# internship-agents
Multi-agent system for off-campus internship eligibility and compliance review

## 校外實習資格審查多代理系統（輔大資管系）

AI代理人課程期末專題。輸入一份校外實習申請，輸出每個審查要件的初步判定與依據條號：

| 代碼 | 意思 |
| --- | --- |
| PASS | 符合 |
| FAIL | 不符合 |
| INSUFFICIENT | 證據不足（列待補件） |
| DISPUTED | 有爭議（轉人工） |

系統結果一律是「初步判定」，最終以系辦／實習委員會審查為準。

## 架構

```
申請文字
 └ L1 案件前處理（C）  case_extract → Case；scope_check
   └ L2 規章解析（B）  rule_resolve → 適用文件；rule_conflict → 衝突清單；rule_check → 門檻計算
     └ L3a 執行代理（D）  只用 regs_search（限適用文件）＋ rule_check
       └ L3b 查核代理（E）  只看執行代理的判定＋條號；自己用 regs_search_full 檢索、citation_verify、rule_check
         └ L3c 裁決（F）  一致→收斂；不一致→爭點卡→查核第二輪；仍不一致→DISPUTED
           └ L4 輸出（C）  report_render → Markdown 審查報告
L0 規章庫與檢索（A）：22 份文件 → documents.csv、chunks.jsonl、embeddings
橫切：執行紀錄（F）
```

## 小組已決定的規則

- **規章優先順序**：以系級規定為主；系級沒寫的事項用校級，再上位用教育部。系級和上位規定對同一件事寫法衝突時，系統不自行選擇，直接轉人工（標 DISPUTED，列入需人工確認），並列出兩邊條號。任何輸出都不得寫「某規定無效／已失效」。
- **第二輪**：爭點卡只回給查核代理，執行代理看不到查核的輸出。
- **不做轉介卡**：有爭議的要件標「轉人工」並寫出待確認事項即可。
- **語料鎖定**：只用期末作業文檔資料夾的 22 份檔案，系統執行時不上網搜尋。
- **LLM**：Gemini（AI Studio 免費層），每人用自己的金鑰；基準線可切 local Qwen2.5-3B。
- **Embedding**：本機 sentence-transformers（預設 `BAAI/bge-m3`），不花錢。

## 資料夾與負責人

| 資料夾 | 負責 | 內容 |
| --- | --- | --- |
| `common/` | 全組（F 維護） | 介面合約 `contracts.py`、文字工具 `textnorm.py`、LLM 介面 `llm.py` |
| `config/agents.yaml` | 全組（F 維護） | 每個代理能用的工具與看得到的資料 |
| `fixtures/` | 全組（F 維護） | 測試案例 S2、N02、D01 與期望結果 |
| `stubs/fakes.py` | 全組（F 維護） | 每個公開函式的假實作，供還沒接上真模組時使用 |
| `tests/test_contracts.py` | 全組（F 維護） | 介面合約測試 |
| `module_a_corpus/`、`data/meta/`、`data/corpus/` | A 曾詰淩 | 規章庫與檢索 |
| `module_b_rules/`、`data/rules/` | B 林亨奕 | 規則與確定性工具 |
| `module_c_io/` | C 祐伃 | 案件前處理與報告輸出 |
| `module_d_exec/` | D 芮琦 | 執行代理 |
| `module_e_check/` | E 芸甄 | 查核代理 |
| `module_f_graph/` | F 詠曦 | LangGraph 主流程、裁決、信心等級、執行紀錄、評測 |

## 開發流程

1. 每人開自己的 branch：`feat/A-corpus`、`feat/B-rules`、`feat/C-io`、`feat/D-exec`、`feat/E-check`、`feat/F-graph`。
2. 只改自己的資料夾。需要改 `common/`、`config/`、`fixtures/`、`tests/`、`stubs/` 時，在群組提出「介面修改提案」，由 F 修改後通知全組。
3. 別人的模組還沒好時，用 `stubs/fakes.py` 的同名函式。
4. push 前跑：`pytest tests/test_contracts.py -k <自己的代號>`，必須全部通過。
5. 開 PR 到 `main`，F 合併。

## 環境

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=...          # Colab 改用左側 🔑 密鑰，名稱 GOOGLE_API_KEY
pytest tests/test_contracts.py --fakes   # 確認測試環境正常（應全部通過）
```

Colab 使用方式：`!git clone <repo>`、`%cd <repo>`、`!pip install -r requirements.txt`，之後一樣用 `pytest` 與 `import`。

**金鑰不可寫進程式碼，也不可 commit。** `.gitignore` 已排除 `.env` 與 `*.key`。
