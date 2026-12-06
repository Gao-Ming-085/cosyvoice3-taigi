# 資料來源與授權

本倉**不含任何語料與錄音檔**。`data/raw/`、`data/processed/` 是空目錄，由使用者自行放入，
授權責任在放入者。以下記錄本專案實際用過的东西，請照此標示出處。

## 1. 訓練語料：SuíSiann 0.2.1

| | |
|---|---|
| 名稱 | SuíSiann（台灣媠聲，台語朗讀語料，漢字＋台羅對照） |
| 官方資料頁 | <https://suisiann-dataset.ithuan.tw/>（2026-12-05 查得，HTTP 200） |
| 官方授權書 | <https://suisiann-dataset.ithuan.tw/siū-khuân-su-TL.txt>、`siū-khuân-su-POJ.txt` |
| 維護者 | 意傳科技 ÌTHUÂN KHOKI（ithuan.tw）；2018 年文化部補助 |
| 錄音者 | 王秀容 老師（2018–2019 年錄音，單一說話者） |
| 官方統計 | 3,467 支音檔；總長 4:44:02（17,042 秒）；43,698 字／62,355 音節 |
| 抓取位址 | `https://tongan-puntiunn.ithuan.tw/SuiSiann/SuiSiann-0.2.1.tar`（官方頁上的下載連結） |
| 格式 | `SuiSiann.csv`（欄位：音檔／來源／漢字／羅馬字／長短）＋ 音檔目錄 |
| 本專案用量 | 聲紋聚類取最大說話者群：**train 3,244 支 / 4.58 小時**、dev 100 支 / 0.13 小時 |
| 前置處理 | 剔除 <0.6 秒與漢字少於 2 字者；重採樣 24kHz 單聲道；CAM++ 聲紋聚類固定單人音色 |

**授權（2026-12-05 依官方頁 License 區塊＋授權書查證）**

- 音檔：**CC BY-SA 4.0**（姓名標示－相同方式分享）。
- 官方頁 `Pán-khuân / License` 對**逐字稿**列三條（原文）：
  `Bé-tàng kái hàn-jī`／`Kan-na ē-sái tsiânn-tsò gí-im ha̍p-sîng ê lōo-iōng`／`Pit-su siá-bîng lâi-guân`
  ＝不可改漢字、只能作為語音合成的用途、必須聲明來源。逐字稿**不適用 CC BY-SA**（也無 SA 義務）。
- 其他用途：官方請「tshiánn liân-lo̍k bûn-tsiunn tsok-tsiá」＝聯繫**文章著作人**（文稿 2015 年出版），不是找意傳。
- 文稿與全羅版文字：允許「**非商業與商業的語音合成訓練過程**」，**必須註明資料出處**；
  除錄音與語音合成這兩項用途外不得作其他用途（授權書第四項第 3、4、5 款，逐字見 `docs/LICENSE.md`）。
- 官方頁英文摘要：轉錄文字「only allowed in speech synthesis project, academically or commercially」，
  且不得改寫漢字行。
- **合規實證**：訓練 text 3,344 句與原始 `SuiSiann.csv` 漢字欄**逐字相同 3,344/3,344**（含空白，2026-12-05 比對）。
- **待確認**：微調權重是否構成音檔 CC BY-SA 4.0 的改作而須以 SA 釋出；錄音者（王秀容）的權利未在這份同意書內
  （甲方＝文稿著作人）。官方文件未談模型權重，官方頁也未附錄音者同意書。
- 已撤銷：本倉先前寫「上游為非商用研究限定」（那是一個 HF 第三方鏡像自設的門檻，非來源授權），
  以及「原始來源為教育部台灣話音檔、GVL 1.5」（未查證的推測）。

## 2. 輔助／稽核用（未進訓練）

注意 CC0 條款含**禁止辨識說話者**；且其實測 62.9% 句子 ≤3 字，
  當不了主訓練料。
- **未進訓練**：Mozilla Common Voice 27.0 `nan-tw`（CC0-1.0）僅用於語言辨識稽核。
- **未採用**：`adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien`（授權為 `other`，未逐條確認）、
  Breeze TTS 2（只支援中英文，做不出台語）。

## 3. 模型與程式碼

| 元件 | 授權 | 用途 |
|---|---|---|
| `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | Apache-2.0 | 基底模型；**flow / hifgan 直接用其預訓練，未微調** |
| `FunAudioLLM/CosyVoice` | Apache-2.0 | 上游訓練／推論程式碼 |
| CAM++ `campplus.onnx` | 隨基底模型發布 | 聲紋 embedding（聚類分說話者） |

## 4. 本倉發佈的模型權重

- 檔名 `llm_epoch_17_whole.pt`（966MB，bf16，**只有 LLM**；flow/hifgan 請用官方預訓練）
- 發佈於本倉 **Releases**，因單檔上限切成 **25 片**（24×40MB＋5.75MB），`sh scripts/get_model.sh` 會下載、逐片驗證並組合。
- 授權：基底 Apache-2.0；訓練料 SuíSiann 允許**商業與非商業的語音合成訓練**，須註明資料出處（見 `docs/LICENSE.md`）。
  「SA 是否及於模型權重」**待確認**，商用前建議向意傳科技確認。

## 5. 引用格式

> SuíSiann 0.2.1（台灣媠聲），錄音者王秀容，意傳科技 ÌTHUÂN，
> https://suisiann-dataset.ithuan.tw/ （音檔 CC BY-SA 4.0；文字限語音合成訓練，須註明出處）；
> 基底模型 Fun-CosyVoice3-0.5B-2512，FunAudioLLM（Apache-2.0）；
> 輔助稽核資料 Mozilla Common Voice 27.0 nan-tw（CC0-1.0）。
