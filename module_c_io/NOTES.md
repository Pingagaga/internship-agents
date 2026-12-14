# C 模組：案件前處理與報告輸出（L1、L4）

更新日期：2026-12-14

## 1. 實作內容與介面

| 公開函式 | 輸入 | 輸出 | 功能 |
| --- | --- | --- | --- |
| `case_extract(raw_text, case_id=None)` | 原始申請文字、選填案件編號 | `Case` | 透過共用 LLM 介面擷取資料，驗證欄位、轉換附件代碼，依 `ITEM_CATALOG` 建立審查要件，不直接判定合規。 |
| `scope_check(case, question="")` | `Case`、選填問題 | `ScopeResult` | 使用 Python 規則與共用文字正規化工具判斷是否屬於實習審查範圍，不呼叫 LLM。 |
| `report_render(report, case)` | `FinalReport`、`Case` | Markdown 字串 | 顯示案件摘要、審查結果、信心等級、法規依據、待補件清單及人工確認事項。 |

F 負責呼叫上述函式並串接流程；案件資料提供 B、D、E、F 使用。報告透過 A 的 `load_documents()` 對應法規文件名稱，A 尚未實作或文件不存在時使用 `stubs.fakes.load_documents()`。引用以共用 `parse_cite()` 解析並保留上游條號。依 GitHub 開發規格，不額外製作轉介卡或代擬詢問信。

## 2. 交付檔案

- `module_c_io/preprocess.py`：案件擷取、資料驗證、審查要件生成與範圍判斷。
- `module_c_io/render.py`：Markdown 報告輸出。
- `module_c_io/test_io.py`：九筆原始／口語／正式案件及一筆缺失欄位測試。
- `module_c_io/test_offline.py`：範圍判斷、子條號保留與報告區塊測試。
- `module_c_io/samples/`：S2、N02、D01 各兩份文字（`_casual.txt`、`_formal.txt`）。
- `module_c_io/NOTES.md`：本交付說明。

保留原有 `__init__.py` 與公開函式簽名。C 模組交付不包含共用檔案、API 金鑰、虛擬環境、快取或專案根目錄的報告範例。D01 共用測試資料曾由組員修正，C 的測試文字已同步更新；不將該共用檔案納入 C 的提交。

## 3. 執行方式

在專案根目錄、已安裝 `requirements.txt` 的 Python 環境下執行。真實模型測試前，將 Gemini 金鑰設定於環境變數 `GOOGLE_API_KEY`，不得寫入程式或版本庫。

```powershell
# 真實模型測試（會消耗 API 額度）
python -m pytest module_c_io/test_io.py -v --tb=short

# 離線測試
python -m pytest module_c_io/test_offline.py -v --tb=short

# C 的三項合約測試（直接指定，避免誤選其他模組）
python -m pytest tests/test_contracts.py::test_C_case_extract tests/test_contracts.py::test_C_scope tests/test_contracts.py::test_C_render -v --tb=short

# 上傳前共用假模組測試（不呼叫 Gemini）
python -m pytest tests/test_contracts.py --fakes
```

## 4. 實際測試紀錄

以下為開發期間本機終端機紀錄（2026-12-12 至 2026-12-14），不是重新執行所得的結果。

| 測試 | 結果 | 說明 |
| --- | --- | --- |
| 真實模型功能測試 | 10/10 分批通過 | 2026-12-12 最終功能測試中 6 項真實模型測試通過，另 4 項因文字檔缺失而失敗；補回原檔後以 `--lf` 重測，4 項全數通過。 |
| 離線功能測試 | 16/16 通過 | 包含範圍判斷、引用及報告區塊。 |
| `test_C_scope` | PASSED | 最後一次補強後的合約測試通過。 |
| `test_C_render` | PASSED | 最後一次補強後的合約測試通過。 |
| `test_C_case_extract` | 曾 PASSED；最新版最終驗收未完成 | D01 修正後於 12/12 曾通過（85.46 秒）；後續最終驗收因 429 額度限制失敗，12/14 再測於 SSL 網路通訊階段等待 505.67 秒後手動中止，未取得判定。 |
| 共用假模組測試 | 15/15 通過 | 2026-12-14，0.23 秒。僅驗證假模組及共用介面，不等同真實模組整合通過。 |
| S2 Markdown 範例 | 已成功生成並預覽 | 使用既有 fixture 裁決結果，非真實多代理端到端輸出。 |

26 項功能測試已分批取得通過紀錄，並非同一次執行的 26 passed。三項 C 合約測試均曾通過，但最新版的 `test_C_case_extract` 仍需在 API 可用時完成最終驗收。各案例的 LLM 呼叫次數測試以共用 `CALLS` 紀錄為準，不包含 SDK 內部未記錄的失敗請求。

## 5. 已知限制與待整合事項

1. **API 穩定性**：曾遇到 JSON 解析失敗、429 額度限制、503 服務負載過高及網路通訊等待。最近一次中止原因尚無完整追蹤資訊可判定是伺服器或本機網路。建議全組討論共用 LLM 介面的逾時與錯誤處理，不在 C 中私自修改共用程式。
2. **未知欄位**：原始 `contracts.py` 部分欄位不支援 null／unknown。現行暫用空字串、`program="其他"`、`is_foreign=False`、`course_type="domestic"` 等相容值；這些值不代表原文已證實。建議全組確認是否支援未知值，尤其境外生身分、實習課別可能影響後續適用規章與工時審查。若調整需同步 B、D、E、F 及測試。
3. **條號正規化**：原始共用 `canon_article()` 對已正規化的 `第6-1條第1項第3款` 可能漏掉子條；C 的報告使用 `parse_cite()` 保留上游引用，不自行重建條號。建議共用工具負責人修正並同步 A、B 等使用者。
4. **範圍判斷與擷取限制**：規則式範圍判斷可能無法涵蓋所有問法；模型擷取仍可能不穩定。現有測試結果僅適用於已設計的案例，不代表所有申請皆可正確擷取。
5. **正式整合**：尚待以 A 的正式文件資料及 F 的真實裁決結果執行端到端測試，並確認未知欄位處理及是否以 GitHub 取消轉介卡的規格為最終決議。

目前狀態：C 核心功能已實作，可提出 PR 供組員審查；仍有最新案件擷取合約測試及正式整合尚未完成，不宣稱已達所有最終驗收標準。
