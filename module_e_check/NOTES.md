# E 查核代理：執行方式、驗收紀錄、介面修改提案

> 校級實施要點於 2026-12-24 換成 115.4.23 版（`SCH-IMPL-20260423`）。以下驗收紀錄是用 114.5.1 版（`SCH-IMPL-20250501`）跑的，條號與證據編號保留當時的寫法。

## 檔案

| 檔案 | 內容 |
| --- | --- |
| `checker.py` | 公開函式 `run_checker(view, tools) -> CheckOutput`；合併程式查核與 LLM 判定 |
| `program_checks.py` | 第一層完整性、第二層 a 條號查核、b 數值查核、沒有 LLM 時的程式判定 |
| `llm_steps.py` | 第二層 c 獨立檢索（LLM 產查詢＋程式檢索）、d 判定（LLM） |
| `prompts.py` | 兩個 prompt 樣板 |
| `CHECK_PROMPT.md` | prompt 原文與設計理由 |
| `tests/test_checker.py` | 單元測試（stubs.fakes 工具＋寫死回應的假 LLM） |
| `tests/run_acceptance.py` | 驗收腳本 |

`tests/` 子資料夾會 import `stubs`（取得假工具傳給 `run_checker`），它是測試程式不是查核代理本身；
`tests/test_contracts.py` 的隔離檢查只掃 `module_e_check/*.py`，查核代理本身沒有 import 任何其他模組。

## 執行

```bash
python -m pytest module_e_check/tests -q                         # E 單元測試
python -m pytest tests/test_contracts.py -k "test_E or isolation"  # 介面合約（E 與隔離）
python -m pytest tests/test_contracts.py --fakes                  # 測試環境檢查
python -m module_e_check.tests.run_acceptance                    # 驗收（stubs.fakes）
python -m module_e_check.tests.run_acceptance --real             # A、B 完成後用真工具
```

## 驗收紀錄

### 2026-12-08，工具：stubs.fakes，沒有 GOOGLE_API_KEY（只跑程式查核，LLM 呼叫 0 次）

| 驗收項目 | 結果 |
| --- | --- |
| N02 錯誤主張（R_HOURS_PER_CREDIT 判 PASS、只引第 4 點） | ✅ agrees=False、error_type=WRONG_VALUE、verdict=FAIL；feedback「規則程式重算為 FAIL（600 > 80 × 6 = 480）」 |
| 消融：拿掉 rule_check | ⚠️ 尚未能驗證 LLM。程式查核層**沒有**抓到錯誤（agrees=True、PASS），因為數值查核依設計不改用 `view.rule_results`。獨立檢索的片段**有**撈到 `SCH-IMPL-20250501#4`（每學分八十小時）。能不能靠這個片段推翻判定，要等有金鑰跑 LLM 判定才知道。另外 fakes 只有 10 個 chunk，檢索幾乎全撈回來，這個「有撈到」沒有參考價值，要等 A 的真語料再跑一次。 |
| S2：只引 DEPT-IMPL-20141008:第4條 判 PASS | ✅ verdict=DISPUTED、added_cites=[SCH-IMPL-20250501:第9點第1款]、cites 兩邊都列、error_type=INCOMPLETE |
| `pytest tests/test_contracts.py -k "test_E or isolation"` | ✅ 3 passed，沒有 skip |
| `pytest tests/test_contracts.py --fakes` | ✅ 15 passed |

### 2026-12-17，工具：真模組（`--real`），有 GOOGLE_API_KEY

指令：`python -m module_e_check.tests.run_acceptance --real`。A 的檢索使用 BAAI/bge-m3，LLM 使用 Gemini；每項 LLM 呼叫 2 次（產生查詢 1 次、判定 1 次），符合每輪上限。

| 驗收項目 | 結果 |
| --- | --- |
| N02 錯誤主張（R_HOURS_PER_CREDIT 判 PASS、只引第 4 點） | ✅ agrees=False、verdict=FAIL、error_type=WRONG_VALUE；規則程式重算 600 > 80 × 6 = 480，LLM 判定一致。檢索 6 個片段，其中 `SCH-IMPL-20250501#4` 為正確條文，其餘多為契約範本。 |
| 消融：拿掉 rule_check | ✅ agrees=False、verdict=FAIL、error_type=WRONG_VALUE。獨立檢索撈到 `SCH-IMPL-20250501#4`（每學分八十小時），LLM 自行計算 600 ÷ 6 = 100 > 80 判 FAIL。**沒有規則程式時，查核代理靠獨立檢索＋LLM 仍能抓到錯誤**（fakes 時此項為 PASS，未抓到）。 |
| S2：只引 DEPT-IMPL-20141008:第4條 判 PASS | ✅ verdict=DISPUTED、error_type=INCOMPLETE、added_cites=[SCH-IMPL-20250501:第9點第1款]，兩邊條號都列；LLM 說明系級與校級對保險負擔衝突。 |

觀察：S2 獨立檢索的 30 個片段中**沒有** `SCH-IMPL-20250501#9`（校級保險）與 `DEPT-IMPL-20141008#4`（系級保險），多為契約範本與手冊；本項判對是靠衝突清單與條號查核，不是靠檢索。與 A 的檢索評測一致（向量檢索對保險、時數類條文排名偏後），可作為是否加入 BM25＋RRF 的佐證。

可忽略的訊息：google-genai 的 AFC 提醒、未設定 HF_TOKEN 的 Hugging Face 下載提醒，皆不影響結果。

待補：有金鑰時用 fakes（不加 `--real`）再跑一次。

## 介面修改提案（請拿到群組討論，由 F 修改）

### 提案 1：`common/textnorm.canon_article` 對已正規化的「第N-M條」不是冪等（bug）

> 2026-12-13 狀態：**已由 main 修正**（fix/textnorm-idempotence，含 tests/test_textnorm.py）。E 的繞過寫法保留，結果相同、無副作用。

- 現象：`canon_article("第6-1條第1項第3款")` 回傳 `"第1項第3款"`，條號整個掉了。
  `canon_article("第六條之一第一項第三款")` 才會正確回 `"第6-1條第1項第3款"`。
- 原因：`_PART` 的正規式只認「第六條之一」的中文寫法，不認正規化後的「第6-1條」。
- 影響：`make_cite(doc_id, "第6-1條…")` 會產生錯的 cite；任何人對已正規化的條號再呼叫一次 `canon_article` 都會出錯
  （B 的 citation_verify、D 的條號檢查、F 的裁決都可能踩到；fixtures 的 `MOE-LAW-COOP-20250623:第6-1條第1項第3款` 就是這種）。
- 建議：`_PART` 加上 `(?:-(\d+))?` 接受「第6-1條」寫法，並加一個測試 `canon_article(canon_article(x)) == canon_article(x)`。
- E 目前的處理：`program_checks.canon_cite` 先判斷是否已經是正規寫法，是的話不再轉。

### 提案 2：`pytest -k "E or isolation"` 會選到全部 15 個測試

- pytest 的 `-k` 不分大小寫，`E` 會配到每個名字裡有 e 的測試（`test_...`），所以 C、D 還沒完成時一定有 skip。
- 建議 PROMPTS.md／README 改成 `-k "test_E or isolation"`（其他人同理：`-k "test_A"`、`-k "test_D or isolation"`…）。

### 提案 3：`Review` 的範圍與 `test_E_checker` 的斷言

- E 第一輪會對「案件要件 ∪ 執行代理有判定的要件」各輸出一筆 Review：執行代理漏掉的要件也會有一筆（INCOMPLETE）。
  `test_E_checker` 斷言 `reviews 的 item_id == claims 的 item_id`，執行代理漏要件時會不一致（目前 fixtures 不會發生）。
  建議改成 `⊇ claims 的 item_id`。
- 第二輪只輸出 `dispute_cards` 上要件的 Review，請 F 在裁決時合併回第一輪結果。

### 提案 4：`common.llm.llm_json` 的自動重試會讓呼叫次數翻倍（說明，不一定要改）

- `llm_json` 解析失敗會再呼叫一次，E「每輪 ≤2 次」的限制可能變成 4 次。E 改用 `llm(json_mode=True)` 自己解析、不重試。
  其他有次數上限的模組（C、D）可能也要注意。

### 提案 5：消融時 `view.rule_results` 是否要一起清空（給 F）

- E 的數值查核只用 tools 裡的 `rule_check`，不讀 `view.rule_results`；但 `view.rule_results` 仍會出現在 CheckView 裡。
  F 做「關掉 rule_check」消融時，建議同時把 `rule_results` 清空，避免日後有人改程式時無意間用到。

## 2026-12-16：區分「檢索工具故障」與「真的沒找到」

整合測試發現：`regs_search_full` 回傳空清單、拋出例外、或 tools 裡沒有這個工具，三種情況的 `CheckOutput` 原本完全相同，裁決可能把工具故障當成「沒有證據」，或在 E 沒查證時給高信心。

在現有介面內的處理（只改 `module_e_check/`）：

- `llm_steps.run_search()` 改回傳 `SearchResult`，記錄每個要件失敗的查詢數與例外類型，以及是否沒提供工具。
- 判定 prompt：工具故障時寫「檢索工具執行失敗，片段不可用；不可據此認定規章沒有相關規定」，真的沒找到才寫「沒有檢索到片段」。
- `Review.feedback`：工具故障時一律加註（不論 LLM 是否有判定），例如「獨立檢索失敗（工具錯誤：ModuleNotFoundError），本要件未經獨立檢索查證」；部分查詢失敗註明「獨立檢索部分失敗（n/m …）」；沒有工具註明「未提供檢索工具，未做獨立檢索」。
- 工具故障只加註，不改變程式查核的判定。

驗證：`python -m pytest module_e_check/tests -q` 20 passed（新增 4 個測試）；`run_acceptance --real` 在沒有 sentence-transformers 的環境下，feedback 會顯示 ModuleNotFoundError，不再靜默。

介面修改（F 同意）：`CheckOutput` 新增 `search_ok: bool | None = None`，E 依實際檢索狀況回傳：

| 值 | 意思 |
| --- | --- |
| `True` | 檢索工具正常執行（沒找到條文也算成功） |
| `False` | 同一輪任一次查詢工具失敗（例外） |
| `None` | 未提供檢索工具，或本輪沒有要檢索的要件 |

F 依此調整裁決與信心等級，檢索失敗或未確認時不輸出 HIGH。E 測試 25 passed（新增 5 個 search_ok 測試）。

## 2026-12-17：消融時判定 prompt 誤導 LLM；保留 LLM 錯誤原因

用 fakes＋金鑰跑驗收兩次（`python -m module_e_check.tests.run_acceptance`）：

| 項目 | 第一次 | 第二次 |
| --- | --- | --- |
| N02 錯誤主張 | LLM 1 次（查詢無法解析、判定呼叫失敗）→ 程式判 FAIL ✅ | LLM 0 次（呼叫失敗）→ 程式判 FAIL ✅ |
| 消融：拿掉 rule_check | LLM 2 次，判 PASS ❌ | LLM 2 次，判 PASS ❌ |
| S2 保險 | LLM 1 次 → 程式判 DISPUTED ✅ | LLM 2 次 → DISPUTED ✅ |

- LLM 呼叫失敗是偶發的（兩次失敗的項目不同），E 皆正確退回程式查核；但 feedback 原本只寫「未執行 LLM 查核」，看不出原因。
- 消融項兩次都判 PASS：拿掉 rule_check 時沒有數值查核，判定 prompt 卻寫「程式查核未發現問題」，LLM 據此同意（feedback：「符合……與程式查核結果」）。真模組那次判對，不能依賴。

修改（只改 `module_e_check/`）：

- 判定 prompt：沒有任何發現時改寫「條號與完整性查核未發現問題」；THRESHOLD 題沒有規則程式結果時，加註「未執行數值查核……請從片段找出門檻數值，與案件數值實際計算後再判定」。
- LLM 無法呼叫時，feedback 改為「未執行 LLM 查核（僅程式查核；LLM 錯誤：<例外類型與訊息>）」，最多 120 字。
- 新增 4 個測試；E 測試 29 passed。修改後 LLM 是否改判 FAIL，需有金鑰時重跑消融項確認。

## 2026-12-17：無規則消融改用 F 的中性要件說明

F 的無規則模式把 `CaseItem.question` 改為中性說明（R_HOURS_PER_CREDIT「請查核每學分實習時數上限」、R_HOURS_PER_TERM「請查核單學期實習總時數上限」），經 `CheckView.case.items` 傳給 E，不改 common。原本 `item_desc()` 優先用 `ITEM_CATALOG` 的 desc（「每一學分實習時數至多 80 小時」），會把固定門檻答案帶進查詢生成、備援查詢與判定提示。

修改（只改 `module_e_check/`）：

- `item_desc(case, item_id, prefer_question)`：沒有 rule_check（無規則消融）時優先用 `CaseItem.question`，question 為空才退回 desc；有 rule_check 的一般 full 模式維持用 `ITEM_CATALOG`。
- 結果存在 `ItemFinding.desc`，查詢生成、備援查詢、判定提示三處都改用它。
- `tests/run_acceptance.py` 的消融項比照 F 的無規則模式改用中性說明。
- 新增 3 個測試（兩個提示與備援查詢都不含「80 小時」「720 小時」；full 模式仍用 catalog 說明）；E 測試 32 passed。


## 2026-12-23：區分「檢索工具正常執行」與「已取得支持判定的實質證據」

F 發現：查核代理零命中、LLM 又失敗時，仍可能得到 HIGH。已重現。

原因：`search_ok=True` 只代表工具沒出錯（零命中也算）。LLM 失敗時程式備援沿用執行代理的判定，回傳 `agrees=True`；條號查核只證明條號存在、效力正常。F 因此把「沿用」當成「獨立查證後同意」。

E 的修改（只改 `module_e_check/`）：`checker.evidence_gap()` 逐要件判斷，沒有證據時在 `Review.feedback` 加註「未取得支持判定的獨立證據（原因）」。只加註，不改 `verdict`、`agrees`、`search_ok`。以下為 `search_ok=True` 的條文判讀題，修改前 F 一律給 HIGH：

| 情況 | 有實質證據 | 加註原因 |
| --- | --- | --- |
| LLM 失敗、零命中 | 否 | 沒有可用的檢索片段 |
| LLM 失敗、有命中 | 否 | 檢索片段未經 LLM 判讀 |
| LLM 正常、零命中 | 否 | 沒有可用的檢索片段 |
| LLM 正常、判定條號不在自己的片段中 | 否 | 判定條號不在檢索片段中 |
| LLM 正常、判定條號在自己的片段中 | 是 | （不加註） |

門檻題由規則程式算出結果時，視為有證據。`snippet_ids` 不能代替這個判斷：它是整案合計，而且有片段不代表有人判讀。
限制：只比對條號是否出現在片段中，不保證 LLM 對條文的解讀正確。

### 提案 6：`Review` 新增 `evidence_ok: Optional[bool] = None`（暫緩）

> 2026-12-23 狀態：**暫緩**，維持 F 目前的信心規則。原因見文末「真 LLM 驗收」。

feedback 是給人看的，F 不應該比對文字。建議：

- `common/contracts.py`：`Review` 加 `evidence_ok`（True 有證據／False 沒有／None 舊資料或未知）。
- E：`build_review` 回傳時加 `evidence_ok=not gap`。
- F：`confidence_for` 給 HIGH 的條件加上 `evidence_ok is True`，由 `adjudicate` 逐要件傳入 `review.evidence_ok`。

已在暫存副本試做（未提交）：上表前四種降為 MEDIUM，最後一種維持 HIGH。F 有 3 個測試需配合調整：`test_first_round_agreement_confidence_requires_successful_search[True-HIGH-None]`、`test_real_checker_zero_hits_still_requires_valid_rule_text_citation[第5點-PASS-HIGH]`、`test_calibration_counts_labeled_high_results`。

驗證：E 測試 39 passed（新增 7 個）；LLM 為模擬，未用真金鑰執行。

> 2026-12-23 更新：F 已在 main 將條文判讀題的信心上限改為 MEDIUM（只有規則程式可重算的門檻題能給 HIGH），上表的誤判 HIGH 已不會發生。提案 6 的用途因此改為：讓「有實質證據」的條文判讀題恢復 HIGH；需調整的 F 測試以最新 main 為準。

## 2026-12-23：第二輪 LLM 失敗時不再變成同意

- 現象：第一輪 E 判 FAIL、執行代理判 PASS，第二輪 LLM 失敗 → 最終 PASS、MEDIUM。
- 原因：第二輪的程式備援也沿用執行代理的判定，回傳 `agrees=True`，F 視為收斂。
- 修改（只改 `module_e_check/`）：第二輪該要件沒有合法的 LLM 判定（無法呼叫、無法解析、漏掉要件、判定代碼不合法）時，保留爭點卡的 `check_verdict` 與 `check_cites`（條號仍過 `citation_verify`），`agrees=False`，feedback 註明「爭點未能重新查核，沿用上一輪查核判定」，由 F 轉人工。有規則程式結果的門檻題、系級與上位衝突維持原規則。
- 驗證：E 測試 45 passed（新增 6 個）；用 F 實際流程（A～D 為 fakes、LLM 為模擬）確認結果由 PASS、MEDIUM 改為 DISPUTED、LOW。

## 2026-12-23：真 LLM 驗收（`--real`，gemini-3.5-flash-lite）

指令：`python -m module_e_check.tests.run_acceptance --real`，以環境變數 `LLM_MODEL` 指定模型。專案預設的 `gemini-3.6-flash` 當天回 503，LLM 呼叫 0 次，不列入；改用 lite 後三項各呼叫 LLM 2 次。只跑一次。

| 驗收項目 | 結果 |
| --- | --- |
| N02 錯誤主張 | ✅ agrees=False、verdict=FAIL、error_type=WRONG_VALUE；規則程式與 LLM 都指出 600 > 480。 |
| 消融：拿掉 rule_check | ⚠️ agrees=True、verdict=PASS（應為 FAIL）。獨立檢索**有**撈到 `SCH-IMPL-20250501#4`，LLM 也讀出每學分至多八十小時，卻認為 6 學分 600 小時符合規範。 |
| S2 保險 | ✅ verdict=DISPUTED、error_type=INCOMPLETE、added_cites=[SCH-IMPL-20250501:第9點第1款]，兩邊條號都列。 |

- 消融項錯在 LLM 的數值判斷，不是檢索。一般 full 模式有規則程式把關，不受影響；這也是門檻題交給程式計算的理由。
- 2026-12-17 的真模組驗收此項判 FAIL，但之後 prompt 與要件說明已改，模型也不同，不能據此比較模型優劣。
- 照實記錄，沒有為這一題調整 prompt。

提案 6 暫緩的原因：`evidence_gap()` 只確認判定條號出現在自己的片段中，不保證 LLM 判斷正確。消融項正是「有證據、判定錯」：若照提案 6 以 `evidence_ok` 放行 HIGH，這種錯誤在其他條件都符合時會得到 HIGH。目前 F 只讓規則程式可重算的門檻題給 HIGH，此項最高為 MEDIUM。

## 2026-12-23：片段改給全文、漏填事實對照先補填

F 用真模型跑 D06、D07（main＋PR 30）後回報，兩點都在程式與規章庫確認過：

- **條文被截斷**：判定 prompt 每段只給前 350 字，規章庫 396 段中有 126 段超過（最長 1711 字）。D06 第二輪有取回 `SCH-IMPL-20250501#5`（414 字），但「勿由學生自行尋覓」從第 362 字開始，模型看不到。修改：給全文。
- **漏填被當成不同意**：條文判讀題判 PASS 但沒填 `fact_checks`，會直接變成 INSUFFICIENT、不同意，造成假的第二輪。修改：只重問漏填的要件一次（kind="查核-補填"），採用補填後的判定。補填失敗或仍漏填時維持不放行，不可改成 PASS。
- 呼叫次數：每一輪通常 2 次，需要補填時 3 次。
- 未處理：【條號查核】的條文摘錄由 B 的 `citation_verify` 限制為 200 字；D07 的查詢沒有取回第 5 點，屬檢索排名（A）。
- 驗證：E 測試 75 passed（新增 10 個），LLM 為模擬；真模型結果待重跑 D06、D07。

## 2026-12-23：案件事實由程式編號，要求逐條核對

- 現象（F 用真模型重跑 D07）：模型填 `fact_checks` 時只列要件說明寫的三個條件，沒列「系上還沒有評估」，因此判符合。
- 修改：程式把 `case.internship.facts` 編號後放進判定 prompt，條文判讀題要逐條回答；result 新增「無關」。判 PASS 卻漏答編號時，用「查核-補填」再問一次，仍漏答則不採 PASS，feedback 寫出漏掉的事實。
- 另外加上的防護：全部寫「無關」不算核對過；已指出「不符」「待確認」時不補問，避免把真的問題蓋掉；補填時只回答漏掉的編號也可以，會和第一次的回答合併；「符合。」「【F1】」這類格式差異不算不同意；一格寫多個條號時會拆開驗證。
- F 的事前測試：D07 與「已評估合格」對照組 × 兩種 lite 模型 × 兩種問法，共 8 組判斷都正確。這是用 F 的測試腳本跑的，不是本次程式的正式結果。
- 限制：事實是否完整取決於 C 的擷取；模型把關鍵事實寫成「無關」時，程式擋不下來。prompt 要求不可加入申請文字沒寫的事實，因此「申請文字沒提到近兩年有無違規」這類缺漏可能不再被列為待確認（D01 要留意）。
- 未處理：D06 沒有取回 `SCH-IMPL-20250501` 第 5 點。以案件事實原句多查一次的做法還沒測過，先不併入。
- 驗證：E 測試 103 passed（新增 28 個），LLM 為模擬；真模型待 F 重跑 D06、D07、S2、N02、D01、D02。

## 2026-12-23：第二輪必須回應第一輪的疑點

- 現象（F 用真模型重跑 D06）：「學生自己找到公司」第一輪是「待確認」，第二輪變成「無關」並判 PASS。爭點卡只有判定與條號，第二輪不知道自己上一輪懷疑什麼。該次因模型同時填 `agrees=false`，裁決仍轉人工；若填 `true`，就會以 PASS、MEDIUM 放行（已用模擬重現）。
- 修改：`Review`、`DisputeCard` 新增 `open_facts`（預設空清單，舊程式不受影響）。程式把第一輪不符或待確認的事實寫進爭點卡，第二輪的查詢與判定 prompt 都會列出。
- 程式檢查：第二輪判 PASS 時，每一項疑點都要回答「符合」，條號要存在，且出現在這一輪取回的片段。否則改為 INSUFFICIENT、不同意，由裁決轉人工。不增加模型呼叫次數。
- 資訊隔離沒有變：`open_facts` 只有查核代理自己的疑點與案件事實，沒有執行代理的理由或原文；執行代理也看不到。
- 限制：第一輪就把關鍵事實寫成「無關」，或第二輪附了有取回但不相干的條號，程式仍擋不下來。
- 驗證：用 F 紀錄裡的真模型回答重播，D06 第二輪由 PASS 改為 INSUFFICIENT；D07 四次的判定都沒有變。這是重播舊回答，prompt 已改，仍須用真模型重跑。

## 2026-12-23：查核沒有完成，不可顯示「符合」

- 現象（F 回報，已用模擬忙線重現）：查核模型沒有回答時，程式沿用執行代理的判定並標 `agrees=True`，裁決把它當成兩邊一致，機構資格與適用規章顯示 PASS、MEDIUM。
- 修改：`Review` 新增 `judged`（預設 `True`，舊程式不受影響）。模型呼叫失敗、輸出無法解析、漏掉該要件或判定代碼無效時為 `False`。裁決遇到 `judged=False` 的一致，改為 DISPUTED、LOW，轉人工，理由寫「查核代理未完成查核」。
- 不受影響：由程式算出的門檻、缺文件、規章衝突與事實認定，原本就不靠查核模型的判定。
- 不因此進第二輪：沒有查核不是不同意，不可在紀錄裡看起來像第二輪。原本就會進第二輪的情況（條號錯誤、不完整）不變。
- 舊測試 `test_real_checker_fallback_preserves_verdict_without_confirmed_support` 把「模型沒回答仍判 PASS」當成正確行為，已改名並改為預期轉人工。
