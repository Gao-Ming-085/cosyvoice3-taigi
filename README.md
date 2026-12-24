# cosyvoice3-taigi

用 **Fun-CosyVoice3-0.5B**（Apache-2.0）微調**台語（閩南語）語音合成**。

本倉庫是**資料管線 + 訓練/試聽腳本 + 實測記錄**。模型權重與語料都不入庫。

## 現況（2026-12-24）

| 項目 | 狀態 |
|---|---|
| 資料 | SuíSiann 0.2.1，聲紋聚類後取**單說話者 3,244 支 / 4.58 小時**（dev 100 支） |
| 訓練 | TTS 的語言模型段（`llm`）全量 SFT（DeepSpeed），flow / hifigan **未訓**，用官方預訓練 |
| 可用 checkpoint | **epoch 1**（CV loss 最低 2.861，母語者盲測也選它）。**ep17 已作廢** — 那是走樣 15 個 epoch 的產物，見 F8／F9／D13 |
| 音色 | 由**推論時的參考音檔**決定，不被訓練資料鎖死；男聲已驗證可行、3.4 秒短 ref 就夠（F10） |
| 上線守則 | 每句合成後過一道**差分反聽**；ep1 有偶發重複退化，seed 42 不是安全預設（F11） |
| 效果 | 台語音與變調大致正確，整段故事可聽；**破音集中在「語料沒出現過的詞」** |
| 產出工具 | [`scripts/hokkien_rewrite.py`](scripts/hokkien_rewrite.py)：寫稿前檢查器，把國語味詞換成語料實際用的詞，並點名高風險破音字 |

**最重要的發現**：破音幾乎不是隨機錯，而是**輸入用了語料裡不存在的詞**（停電、突然、嚇一跳）。
改用詞表內的道地詞（無電、煞、驚）後，同一模型唸對。詳見 [`docs/FINDINGS.md`](docs/FINDINGS.md)。

## 快速開始

```bash
# 0. 前置：CosyVoice 上游 + 基底模型
git clone https://github.com/FunAudioLLM/CosyVoice.git
huggingface-cli download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \
  --local-dir CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B

# 1. 抓語料（出處與授權見 docs/DATA-SOURCES.md，授權需自行向上游確認）
curl -L -O https://tongan-puntiunn.ithuan.tw/SuiSiann/SuiSiann-0.2.1.tar && tar xf SuiSiann-0.2.1.tar

# 2. 轉成 CosyVoice3 訓練格式（含聲紋聚類分說話者 → 挑最大群當單人音色）
CV_ROOT=$PWD ./cv3/bin/python scripts/prep.py

# 3. 訓練：只微調 TTS 的語言模型段（llm）；聲學 flow / 聲碼器 hifigan 用官方預訓練，不訓
bash scripts/run_suisiann.sh train

# 4. 試聽：訓練前 vs 訓練後同文本對照
CV_ROOT=$PWD ./cv3/bin/python scripts/genab.py
```

腳本裡的絕對路徑一律走 `CV_ROOT`（預設 `$HOME/cv`）與 `ARCHIVE`（checkpoint 留底目錄）。

## 寫稿檢查器（本專案最实用的東西）

```bash
python scripts/hokkien_rewrite.py "我昨天去市場買魚，市場里面人很多，突然停電，嚇我一跳。"
# → 我昨昏去市場買魚，市場內面人真濟，煞無電，驚我一跳。
#   ⚠ 語料中從沒出現過的字（高風險破音）: …
```

規則不是死對照表：**只有當國語寫法在語料出現 0 次（或比台語形少 10 倍以上）才替換**。
這條規則是被實測逼出來的 — 原本寫了 `錢→銀`、`站→企`，結果語料根本用「錢」84 次、「站」23 次，
換了反而錯。加 `--table` 看完整對照表與語料計數。

## 訓練前 / 訓練後對照

同文本、同音色、同指令（`请用闽南话表达`），只差有沒有微調：

| 文本 | 訓練前 | epoch 17 |
|---|---|---|
| 昨昏我去市場買一條好魚。 | 3.32s | 2.84s |
| 我佇厝里看電視，看到一半煞無電。 | 4.16s | 4.20s |
| 明仔載欲去外口食飯，汝知影否？ | 5.32s | 3.52s |
| 我母在門口等吾，見著我，伊真歡喜。 | 5.04s | 4.28s |

base 平均 4.5 秒、微調後 3.7 秒：base 是國語一字一音的節奏，微調後才有台語連讀。

## 目錄

```
scripts/prep.py              語料 → CosyVoice3 格式（聲紋聚類挑說話者）
scripts/run_suisiann.sh      訓練入口（parquet 打包 → DeepSpeed 微調 llm 段）
scripts/genab.py             訓練前/後同文本對照試聽
scripts/gentest.py           詞層級破音測試
scripts/hokkien_rewrite.py   寫稿檢查器（語料統計決定換不換）
scripts/ckpt_archive.sh      每個 epoch 自動留底 + 記 CV loss 曲線
scripts/ckpt_prune.sh        只留最新 N 份，避免最佳 epoch 被刪
docs/DATA-SOURCES.md         資料來源與授權（要商用務必先讀）
docs/FINDINGS.md             實測發現與失敗模式
docs/DECISIONS.md            決策記錄
docs/LICENSE.md              授權矩陣
archive/plan-v0/             12-03 的初版計畫腳本（未採用，保留供對照）
```

## 授權

- 基底模型與上游程式碼：**Apache-2.0** ✅
- 訓練語料 SuíSiann：音檔 **CC BY-SA 4.0**；文稿與全羅版文字允許「**非商業與商業的語音合成訓練過程**」，
  **必須註明資料出處**（官方授權書逐字見 [`docs/LICENSE.md`](docs/LICENSE.md)）
  → 微調權重可用在商業語音合成。官方頁 License 區塊對**逐字稿**列了三條：
  **① 不可改漢字　② 只能作為語音合成的用途　③ 必須聲明來源**（音檔另採 CC BY-SA 4.0）。
  本倉三條都過：訓練 text 與原始 CSV **逐字相同 3,344/3,344**、只訓練 TTS、出處見下。
  **待確認**：音檔的 SA 是否及於模型權重；錄音者（王秀容）的權利未在這份同意書內。詳見 `docs/LICENSE.md`。

出處標示（產品頁／模型卡可直接貼）：

```
本系統台語語音模型之訓練語料採用「台灣媠聲 SuíSiann 0.2.1」（文稿著作人授權、意傳科技 ÌTHUÂN 製作、
王秀容 錄音，2018 年文化部補助；音檔依 CC BY-SA 4.0，逐字稿依官方限定條款限語音合成用途使用），
https://suisiann-dataset.ithuan.tw/
```
- 本倉程式碼授權：**Apache-2.0**（與上游一致），全文見 [LICENSE](LICENSE)。

## 模型下載

> ⚠️ **下方 Release 目前是 ep17，已不是建議版本。** 依 F8／F9，請改用 **ep1**；ep1 權重尚未發佈（見 D13）。

微調後的 LLM 權重在 [Releases 的 v0.1-epoch17](../../releases/tag/v0.1-epoch17)，
因單檔上限切成 25 片。使用前請依 [`docs/LICENSE.md`](docs/LICENSE.md) 標註資料出處。

```bash
sh scripts/get_model.sh      # 下載 25 片 → 逐片驗證 → 組合 → 驗整檔 sha256
```

腳本會自己擋下來：任何一片或整檔 sha256 不符就報錯，不會給你一個壞檔。
