# 授權 — 能不能商用，看這份

查證日期 2026-12-05。依據是**來源自己**的三份檔案（皆 HTTP 200 實抓）：
官方頁 <https://suisiann-dataset.ithuan.tw/>、授權書 `siū-khuân-su-TL.txt`、`siū-khuân-su-POJ.txt`。
查不到的事一律寫**待確認**，不用「保守起見」名義自己加限制。

## 一句話結論

**音檔**是 CC BY-SA 4.0；**逐字稿**（漢字＋台羅）是另一套自訂條款，明文允許「學術或商業的語音合成」，
條件三條：不改漢字、只做語音合成、必須聲明來源。本倉訓練的就是語音合成 → **商用允許，義務是標出處**。

## 兩層授權（別混為一談）

| 標的 | 授權 | 可商用？ | 依據 |
|---|---|---|---|
| **音檔**（Im-tóng） | **CC BY-SA 4.0** | ✅ 需姓名標示＋相同方式分享 | 官方頁 License 區塊第一句 |
| **逐字稿**（thiann-phah-kó，漢字＋台羅） | 自訂三條，**不是 CC BY-SA**（也沒有 SA） | ✅ 限語音合成，學術與商業皆可 | 官方頁 License 區塊、英文段、授權書四-4 |
| 基底模型 `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | Apache-2.0 | ✅ | HF API `tags` 含 `license:apache-2.0` |
| 上游 `FunAudioLLM/CosyVoice` 程式碼 | Apache-2.0 | ✅ | GitHub 倉庫實查 |
| `NickWeng/suisiann`（HF 第三方鏡像） | gated：non-commercial research only | — | **鏡像自設門檻，不是來源授權**；本倉未由此取料 |
| Mozilla Common Voice 27.0 `nan-tw` | CC0-1.0 | ✅ | **未進訓練**，僅語言辨識稽核 |
| `adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien` | `other` | ⚠️ 待確認 | 未逐條讀；**未使用** |

## 官方頁 License 區塊逐字

台語羅馬字（`Pán-khuân / License`）：

> Im-tóng sī CC BY-SA 4.0 siū-khuân. Thiann-phah-kó tshiánn tsun-siú:
> 1. Bé-tàng kái hàn-jī
> 2. Kan-na ē-sái tsiânn-tsò gí-im ha̍p-sîng ê lōo-iōng
> 3. Pit-su siá-bîng lâi-guân

英文（`English ver.`）：

> The audio is CC BY-SA license. The transcription is only allowed in speech synthesis project,
> academically or commercially, and the remix, rewrite of Chinese lines are not allowed.
> If there is any other usage purposes, please contact the author of articles.

台語散文段同向：

> Im-tóng ê siū-khuân sī CC BY-SA. M̄-koh thiann-phah-kó kan-na ē-táng iōng tī gí-im ha̍p-sîng,
> ha̍k-su̍t--ê a̍h-sī sing-lí--ê lóng ē-īng-tit. Put-tsún siu-kái thiann-phah-kó ê Hàn-jī.
> Nā-tsún lí m̄ sī beh iōng tī gí-im ha̍p-sîng, tshiánn liân-lo̍k bûn-tsiunn tsok-tsiá.

另有授權書（著作利用授權同意書，甲方＝文稿著作人、乙方＝意傳科技；模板，甲方欄位空白）第四項第 3、4、5 款同向：
錄音檔得以 CC BY-SA 4.0 公開；文稿／全羅版／音檔得公開傳輸「予甲乙雙方 kap 其他第三者用佇
**非商業 kap 商業的語音合成訓練過程**」，但必須註明資料出處；除錄音與語音合成兩用途外不得作其他用途。

**其他用途的窗口**：官方寫的是「tshiánn liân-lo̍k bûn-tsiunn tsok-tsiá」（請聯繫**文章著作人**），
不是找意傳 — 文稿 2015 年出版，著作權在原作者手上。

## 本倉合規實證（看實測，不是看推測）

| 條件 | 實測（2026-12-05） |
|---|---|
| 不可改漢字 | 訓練用 `text` 3,344 句（train 3,244＋dev 100）與原始 `SuiSiann.csv` 漢字欄**逐字相同 3,344/3,344**（含空白） |
| 只做語音合成 | 本倉只訓練 TTS；未以該語料做 ASR 或文本 LLM。`hokkien_rewrite.py` 改寫的是**使用者輸入的推論文字**，不是語料文本 |
| 必須聲明來源 | 引用格式見 `docs/DATA-SOURCES.md` 第 5 節；README 與 Release 說明各附一行 |

音檔有重採樣（24kHz 單聲道）後才進訓練 — 這是音檔的改作，但改作物**只在訓練管線內部使用、未對外散布**；
CC BY-SA 的 SA 義務在「公開散布改作物」時才觸發。

## 待確認（官方三語版本都沒寫；不代擬保守版本，也不假裝已解決）

1. **微調權重是否受音檔 SA 約束。** 官方只對「音檔」掛 CC BY-SA，逐字稿那套自訂條款完全沒提 SA；
   模型權重算不算音檔的「改作」，官方未表態。本倉 Release 目前**有**在散布權重 → 這是唯一實際暴露點。
   兩條收掉風險的路：(a) 向意傳科技書面確認；(b) 只做服務端推論、不交付權重檔。
2. **表演人（王秀容 老師）的權利。** 授權書甲方＝文稿著作人，第五項保證的是「標的文稿」的著作權；
   錄音者同意書與錄音著作的授權文件，官方頁未附（Credits 只謝文稿作者、台大／清華語言所、瓦器錄音室、文化部補助）。
   → 拿她的聲音對外營利是否需另取同意，**待確認**。本倉發佈的 checkpoint 正是**單一說話者**（她）的音色，
   這條對我們不是假設題。
3. 「不得改寫漢字」是否及於**推論輸入文字**的前端改寫（同音字替換表）。
4. 官方頁正文「liōng-kî-iok tsóng 7 tiám-tsing」／英文「approximately 7 hours」與同頁統計表
   **4:44:02（17,042 秒）**不一致。本倉引用統計表值；實際進訓練 4.58 小時。

## 出處標示（正確版本，可直接貼）

```
本系統台語語音模型之訓練語料採用「台灣媠聲 SuíSiann 0.2.1」（文稿著作人授權、意傳科技 ÌTHUÂN 製作、
王秀容 錄音，2018 年文化部補助；音檔依 CC BY-SA 4.0，逐字稿依官方限定條款限語音合成用途使用），
https://suisiann-dataset.ithuan.tw/
```

**不要**寫「及 Mozilla Common Voice nan-tw（CC0）」— 本倉訓練未使用 CV（實測：utt id 全為 `SuiSiann_*`，
腳本內找不到 Common Voice 任何痕迹），標了等於虛報來源。

## 撤銷先前未查證的陳述（2026-12-05）

- 「SuíSiann 原始來源（教育部台灣話音檔）為政府資料開放條件式 GVL 1.5」→ **無依據**，是我對來源的推測，已刪除。
- 「因上游 HF 鏡像帶 NC，發佈的權重一律標非商用研究限定」→ **錯**：把第三方鏡像自設的門檻當成來源授權。
