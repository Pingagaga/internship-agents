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
| `fixtures/` | 全組（F 維護） | 測試案例 S2、N02、D01、M01、D06、D07 與期望結果 |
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

## 執行 Demo

在 repo 根目錄執行。

```bash
# 正式執行：呼叫 Gemini，需要 GOOGLE_API_KEY
python -m module_f_graph.demo

# 離線模擬：不需要金鑰，模型回應是寫好的腳本，只用來檢查流程與紀錄格式
python -m module_f_graph.demo --simulate

# 用紀錄裡的證據 id 開啟條文全文與原始檔位置
python -m module_f_graph.demo --evidence MOE-LAW-COOP-20250623#30
```

- **案例**：正式執行預設是 `module_f_graph/demo_cases/D07.txt`；離線模擬固定用 `D02.txt`（都是虛構）。`--case` 可換成同資料夾的其他案例或文字檔路徑。
- **所需時間**：一案約 30 到 80 秒，不含載入 Embedding 模型的時間（2026-12-23 在組員筆電上以 D07 實測 6 次）。模型忙線時會更久。第一次執行要先下載 Embedding 模型，請預留 20 分鐘以上。
- **模型與外部服務**：Gemini API 免費層，`gemini-3.5-flash-lite`（全組統一，可用環境變數 `LLM_MODEL` 更換）；Embedding 為本機 `BAAI/bge-m3`，第一次從 Hugging Face 下載。每案最多 12 次模型請求，含重試；模型忙線（503）時會自動等待再試，每個請求最多 6 次，不計入這 12 次，全案最多 24 次。
- **第二輪**：只有兩個代理判定不一致時才會發生，正式執行不保證每次都有。沒有進入第二輪時，畫面會提醒。

### Windows PowerShell

```powershell
$env:GOOGLE_API_KEY = "你的金鑰"
python -m module_f_graph.demo
python -m module_f_graph.demo --evidence SCH-IMPL-20250501#5
```

### 案例來源

- N02、D01 是期中提案的案例，S2 是期中提案的個案，M01 測試缺資料，都在 `fixtures/`。
- D06、D07 是 2026-12-23 為了觀察「執行代理漏看規定」新增的。系統曾依這兩案的失敗紀錄修改，所以只示範流程，不代表準確率。正解與依據見 [`module_f_graph/demo_cases/README.md`](module_f_graph/demo_cases/README.md)。

### 執行紀錄怎麼看

每次執行會自動在 `runs/audit/` 存一份 JSON，以及由它轉成的 Markdown。中途失敗也會保留已完成的步驟。

| 要看什麼 | JSON 位置（`node` 為 `checker` 或 `adjudicate` 的步驟） |
| --- | --- |
| 查核代理的查詢原文與證據 id | `checker` 的 `searches` |
| 同意或不同意、理由 | `checker` 的 `reviews` |
| 逐條核對了哪些案件事實 | `checker` 的 `fact_checks` |
| 為什麼退回、第二輪做了什麼 | 第一輪 `adjudicate` 的 `dispute_cards`；`round` 為 2 的 `checker` |
| 結論、依據、信心 | `final` |
| 每一步是誰做的 | `actor` |
| 秒數與 token | 每一步的 `sec`、`llm`，合計在 `totals` |
| 用哪個模型、哪個版本的程式 | `model`、`code_version` |

查詢的 `source`：`llm` 是查核代理自行產生，`program` 是模型失敗時的程式備援，`unreported` 是查核模組沒有回報。檔名以「模擬_」開頭、`simulated` 為 `true` 的紀錄不是模型的真實判定。

紀錄含申請原文，`runs/` 已排除在 git 之外；不要用真實個案的個人資料。

供全組核對的紀錄放在 [`docs/run_records/`](docs/run_records/README.md)，只放虛構案例。
