# 已拍板的決定

| # | 決定 | 日期 | 影響 |
|---|---|---|---|
| D1 | 基底模型換成 `Fun-CosyVoice3-0.5B-2512`（Apache-2.0） | 2026-12-03 | 商用可行；0.5B 全量 SFT 塞得進 12GB |
| D2 | 資料走 **git-lfs 推到本倉 `data/raw/`**，不走 private HF | 2026-12-03 | 見下方「上傳須知」；LFS 額度是瓶頸 |
| D3 | **SuíSiann 的 NC 授權不用**於訓練資料 | 2026-12-03 | ⚠️ 2026-12-05 作廢：那是計畫期假設。實際訓練 100% 用 SuíSiann 0.2.1（官方 tar），未用 CV。見 D11 |
| D4 | v1 輸入文字用**純漢字**，不用漢羅並列 | 2026-12-03 | `02_clean.py` 丟拉丁字母的規則成立；本字優先、罕用字走 variant-map |
| D5 ⚠️已更正 | Breeze TTS 2 留著 — 但**它不能講台語**，使用者喜歡的是它講**中文**時的台灣口音 | 2026-12-03 | 它只是**口味座標**，不是評測基準；原本的 A/B 對照設計已撤回 |

## 上傳須知（D2）

GitHub 免費方案的 Git LFS 額度是 **1GB 儲存 + 1GB/月頻寬**。Common Voice 27.0 nan-tw
的 zip 是 494MB，解壓後約 1.5–2GB → **解壓後再推會爆額度**。

所以：

```bash
git clone https://github.com/Gao-Ming-085/cosyvoice3-taigi.git
cd cosyvoice3-taigi
git lfs install
mkdir -p data/raw
cp ~/Downloads/CommonVoice-nan-tw.zip data/raw/     # 只放原始壓縮檔，副檔名 .zip/.tar/.tar.gz 皆可
git add data/raw/CommonVoice-nan-tw.zip
git commit -m "data: Common Voice 27.0 nan-tw"
git push
```

`.gitignore` 已設定成「`data/raw/` 底下只有壓縮檔進倉」，解壓資料就算倒進去也不會被 add。
我會在訓練機上自己解壓、自己算 SHA256。

**如果把解壓後的資料夾也推了**：LFS 額度一爆，之後每次 clone 都會失敗。
那種情況改推 zip，並把解壓資料從 LFS 移除後重推。

## D5 的更正：Breeze TTS 2 不支援台語

**我原本寫錯了。** 查 `BreezeBlue/Breeze-TTS-2` 模型卡：

> 🌏 **Bilingual Support** — Generates natural English and Chinese speech with a single model.

只有**英文與中文（國語）**，沒有閩南語／台語。使用者喜歡的是它**講中文時的台灣口音** —
那是**口音層**的偏好（聲調輪廓、語氣、節奏），不是語言層的能力。

### 撤回

❌ 原本設計的「同一批句子，CosyVoice3 微調版 vs Breeze 原版盲聽比較」**無效**：
兩者輸出的是**不同語言**，沒有「同一批句子」可講。拿國語的自然度去比台語，
比出來的差異全是語言差異，不是模型好壞。

### 台語模型的正確參考基準

| 基準 | 用途 | 在哪 |
|---|---|---|
| **目標說話者的真實錄音** | 音色克隆的天花板就是本人；所有合成結果都跟它比 | `data/processed/kaldi/{dev,test}/wav/` |
| **未微調的 CosyVoice3 + `请用闽南话表达`** | 「微調到底有沒有用」的對照組 | `06_infer.py` 的 `--models base sft_*` 矩陣已內建 |
| 人工 20 句盲聽 | CER 測不到腔調；正字率與自然度只能靠聽 | 評測流程 |

### Breeze 的殘留價值

只剩**口味座標**這一項：它把使用者要的「台灣感」定位在**口音**，不是「換一個模型」。
所以台語模型的評測提問要改成 —「這個人講台語時，有沒有那種我們熟悉的台灣腔調質感」，
而不是「像不像 Breeze」。

---

## 授權更正：Breeze 不是「完全不能商用」

我先前在 `docs/LICENSE.md` 寫得太絕對。模型卡原文：

> Model weights, checkpoints, adapters, derivative models, and **self-hosted outputs** are
> governed separately by the BreezeBlue Research and Non-Commercial License.
>
> If you have an active paid subscription, **outputs you generate through BreezeBlue's
> hosted platform or API at breezeblue.ai can be used commercially**, subject to our Terms
> of Service. A paid subscription does not grant commercial rights to the open-weight model
> or self-hosted outputs.

正確說法：**自架權重與自架輸出 → 不能商用；付費訂閱走託管 API 的輸出 → 可商用。**
差別在於「擁有模型」跟「租用服務」。後者仍是租：價格、ToS、可用性与資料流向都不在我們手上，
而且它本來就做不出台語，所以對本專案沒有幫助 — 但如果哪天要做**台灣腔國語**的產品，
那是一條合法可商用的捷徑（代價是租的）。

---

## 因此浮現的產品問題（未決）

使用者表達的口味指向**台灣腔國語**，而專案目標是**台語**。這是兩個不同的產品：

| | 台語 TTS（現行） | 台灣腔國語 TTS |
|---|---|---|
| 輸入 | 台語漢字 | 一般中文 |
| 輸出語言 | 台語 | 國語（台灣腔） |
| 難易 | 跨語言：要對齊語言 + 固定音色 | **同語言、只換口音** → 資料需求低一個數量級 |
| 基底模型適配度 | CosyVoice3 有 `请用闽南话表达` 先驗 ✅ | CosyVoice3 本來就會國語，只是大陸腔 ✅ |
| 資料 | CV 27.0 nan-tw（24h、詞表朗讀） | 台灣國語朗讀／對話語料，可選範圍大得多 |
| 可商用替代 Breeze | 是（Breeze 根本做不到台語） | 是，且 Apache-2.0 是「擁有」而非「租用」 |

**兩條都用同一個 CosyVoice3 基底、同一套管線**，差別只在資料與 instruct。
所以「先做哪個」是排程問題，不是架構問題。

## D6（2026-12-05）訓練走 CosyVoice 官方 examples 結構
`scripts/run_suisiann.sh`（parquet 打包 → DeepSpeed 訓 LLM）。初版 `archive/plan-v0/` 的
01–06 管線（Kaldi / parquet / 自寫 train.sh）是計畫期寫的，**從未跑過**，保留供對照。

## D7（2026-12-05）只訓 LLM，flow / hifgan 用官方預訓練
先把「發音對不对」這條路走通，再動音色。代價見 FINDINGS F5：音色會向基底模型的國語腔回歸。

## D8（2026-12-05）破音用「語料詞表檢查器」治，不用人工規則
`scripts/hokkien_rewrite.py` 由語料計數決定換不換（來源詞 0 次、或少於目標詞 1/10 才換）。
憑語感寫的對照表實測會反錯（錢→銀、站→企），見 FINDINGS F3。

## D9（2026-12-05）模型入庫走 Releases 切片；語料與錄音一律不入庫
966MB 超過 GitHub 單檔 100MB，LFS 免費額度 1GB 會被一檔吃光，故切 7 片（6×160MB＋尾片）
附 SHA256SUMS。訓練語料、參考音檔、任何錄音都不進倉。

## D10（2026-12-05）發佈的權重標示「非商用研究限定」 — **已作廢，見 D11**
訓練料 SuíSiann 的上游 HF 鏡像是 gated non-commercial；該 tar 的自述授權無法用程式確認
（站點對腳本回 403）。在確認之前，權重與管線都按 NC 處理，詳見 DATA-SOURCES.md。

**作廢理由（同日）**：查錯地方。`tongan-puntiunn` 只是下載主機（對腳本 403），
官方資料頁 `https://suisiann-dataset.ithuan.tw/` 與它附的兩份授權書都抓得到，內容明確允許商業用途
（見 D11）。把 HF 第三方鏡像自設的 gated 門檻當成來源授權，是我的判斷錯誤。

## D11（2026-12-05）依官方授權書更正授權結論：商用語音合成訓練是允許的
來源：`https://suisiann-dataset.ithuan.tw/`（HTTP 200）與該頁附的授權書
`siū-khuân-su-TL.txt` / `siū-khuân-su-POJ.txt`（著作利用授權同意書，甲方＝文稿著作人、乙方＝意傳科技）。

逐字重點（第四項）：

- 第 3 款：錄音檔得以 **CC BY-SA 4.0** 公開。
- 第 4 款：文稿、全羅版、音檔得公開傳輸，「予甲乙雙方 kah 其他第三者用佇**非商業 kah 商業的語音合成訓練過程**。
  毋過**必須註明資料出處**」。
- 第 5 款：除錄音與語音合成兩項用途外，文稿與全羅版不得作其他用途。

官方頁英文摘要同向：轉錄文字「only allowed in speech synthesis project, **academically or commercially**」，
且不得改寫漢字行。

結論：本倉訓練的就是語音合成，**商業與非商業皆可**，義務是註明出處。已把 README、
`docs/LICENSE.md`、`docs/DATA-SOURCES.md`、Release 說明裡的「僅非商用研究」拿掉。

仍**待確認**（官方文件未談，不代擬保守版本）：

1. 微調權重是否構成 CC BY-SA 4.0 的「改作」而須以 SA 條款釋出。
2. 「不得改寫漢字行」是否及於推論時輸入文字的改寫（`hokkien_rewrite.py` 做的事）。
3. 官方頁正文「約 7 小時」與同頁統計表 4:44:02 的差異。

一併撤銷：先前「原始來源為教育部台灣話音檔、GVL 1.5」一句，屬未查證推測。

## D12（2026-12-05）逐條核對第三方（Gemini）的授權解讀，並補上合規實證
官方頁 `Pán-khuân / License` 區塊（台羅／英文／台語散文三段互校）確定：音檔 CC BY-SA 4.0；
逐字稿為自訂三條（不可改漢字、只能作為語音合成用途、必須聲明來源），**逐字稿不適用 CC BY-SA**。

對外部解讀的核對結果：

| 該解讀 | 判定 | 依據 |
|---|---|---|
| 「SaaS／API 商用語音合成合法」 | ✅ 成立 | 官方：`sing-lí--ê lóng ē-īng-tit`／"academically or commercially" |
| 「逐字稿只能留 TTS，不可拿去訓 LLM／ASR」 | ✅ 成立 | 三條之②＋授權書四-5；其他用途請聯繫文章著作人 |
| 「賣／散布微調權重必然觸發 SA」 | ⚠️ **講過頭** | 官方只對音檔掛 CC BY-SA，逐字稿那套無 SA；權重是否為音檔「改作」官方未表態 → 仍是**待確認**，不是既成法律結論 |
| 「不可把王秀容聲音當預設商業音色」 | ✅ 方向正確，但**不是授權書條款** | 屬表演人／人格權層次；授權書甲方＝文稿著作人，未含錄音者同意 → 待確認，且本倉 checkpoint 正是她的單一音色 |
| 「混合 Common Voice 303 人訓練」 | ❌ 與本倉事實不符 | 本倉訓練 100% SuíSiann，未用 CV（utt id 全為 `SuiSiann_*`）；「303 人」亦未查證 |
| 建議的出處標示文字 | ❌ 需改 | 內含「及 Mozilla Common Voice nan-tw（CC0）」與「7 小時」：CV 未使用、時長官方頁正文與統計表（4:44:02）不一致 |

本倉實證：訓練 text 與原始 CSV 漢字欄逐字相同 3,344/3,344（含空白）→ 未踩「不可改漢字」。
