# 執行計畫（修訂版）

基底：Gemini 版計畫（換 CosyVoice3、Apache-2.0、0.5B、雙 3080）。
**方向正確，我全盤接受換模型**。但實查官方 code 後，有 10 處要改，其中 3 處會讓原本的做法跑不起來。

## 對 Gemini 版計畫的更正表

| # | Gemini 版 | 實查結果 | 影響 |
|---|---|---|---|
| **1** | `03_prepare_data.py` 產 **JSONL**，`04_extract_tokens.py` 自己抽 token | 官方契約是 **Kaldi 四檔 → parquet**；token/embedding 由 `tools/extract_embedding.py`（`campplus.onnx`）與 `tools/extract_speech_token.py`（`speech_tokenizer_v3.onnx`）產 | 🔴 **自己產的 JSONL，`train.py` 讀不進去**。必須改走官方格式 |
| **2** | instruct 用 `"You are a helpful assistant.<\|endofprompt\|>"` | 那是 run.sh 給 **LibriTTS 英文**的預設。`instruct_list` 裡有 **`请用闽南话表达`** | 🔴 用錯 instruct 等於放棄基底模型的閩南語先驗 |
| **3** | 未提 | `cosyvoice3.yaml` 的 `use_spk_embedding: False`，官方註解 **「change to True during sft」** | 🔴 不改 → 音色條件失效，SFT 白練 |
| 4 | 12GB 要降到 `max_frames_in_batch: 1000–1500`、要 bf16 | 0.5B、`--model` 一次只練一個元件、官方用 `--use_amp`。**先照官方 2000 試**，OOM 再降 | 🟡 過度悲觀，白白犧牲吞吐 |
| 5 | 雙 3080 DDP 加速 | torchrun nccl 單機多卡**可行**；但 3080 無 P2P 走 SHM，且 0.5B + 24h 資料**單卡就夠** | 🟡 雙卡拿去跑兩個實驗（llm / flow）比同步 DDP 划算 |
| 6 | 未提停機 | 訓練機**每天有一段硬停機窗**。`train.py` 有 checkpoint/resume，但 run.sh **沒有自動接續迴圈** | 🟡 要自己包 `while` + 停機前 SIGTERM 讓它存乾淨 |
| 7 | 評測用 **Whisper** 算 WER | Whisper 沒有台語，會把台語硬轉成國語漢字 → **WER 失真** | 🟡 改用本地現成的**台語 ASR 服務**算 CER，加人工 20 句 |
| 8 | SuíSiann 0.2.1 = **13,100 句** | 我查到的 `SuiSiann.csv` 只有 **3,467 列**（含表頭） | 🟡 資料量要重新核對，直接影響 epoch 數與预期 |
| 9 | SuíSiann 可用於**商用** | 官方授權書第四項第 4 款允許「非商業 kah 商業的語音合成訓練過程」，須註明出處（2026-12-05 查證） | ✅ 見 `docs/LICENSE.md` 與 DECISIONS D11；HF 鏡像的 gated 是鏡像自設門檻 |
| 10 | 未提 stage 6/7 | 官方有 `average_model.py --num 5 --val_best` 與 `export_jit/onnx` | 🟡 小資料訓練，**模型平均能壓掉震盪**，不拿可惜 |

🔴 = 不改會失敗／做錯方向；🟡 = 会影响品質或效率

## 台語特有的兩個坑（兩版計畫都沒提）

**A. 書寫不統一 → tokenizer 不穩。**
同一個詞有本字、借字、台羅並列三種寫法（例：`媠` / `好看` / `súi`）。基底 tokenizer 是 **Qwen2 BPE**，少見本字會被切成多個 subword，發音就不穩。
→ v1 策略：**主訓漢字**，配一份「同義寫法歸一表」把低頻異體字收斂到高頻寫法；台羅輸入列為 v2 實驗（要另外對齊，且推理端也得固定用台羅）。

**B. CV 27.0 nan-tw 是詞表朗讀，不是語句。**
62.9% 的 utterance ≤3 字，平均 4.8 字。拿它當主資料，模型學到的是「唸詞」的節奏，不是句子韻律。
→ 定位為**分布對齊用的輔助資料**，主資料必須是連續語句（自錄或台灣話音檔）。

## 分階段

| 階段 | 產出 | 驗收標準 |
|---|---|---|
| **P0 管線通** | `01→02→03→04` 在真實資料上跑完，parquet 可被 `train.py` 載入 | 訓練能起 1 個 epoch 不報錯 |
| **P1 Smoke** | 單說話者、2–3 小時、`--model llm`、500 step | 合成 10 句，**人耳判斷是台語不是國語** |
| **P2 對照** | 同資料跑三組：①有閩南語 instruct ②無 instruct ③混 CV 輔助 | CER + 台語腔主觀評分，選出正確配方 |
| **P3 正式** | 全量 SFT（llm → flow → hifigan）+ stage 6 平均 | CER 比 P1 降；20 句人工可懂度 ≥ 90% |
| **P4 落地** | export jit/onnx，接進現有的語音管線 | 端到端可用 |

**P1 之前不要碰 flow 和 hifigan。** llm 決定「唸什麼音」，flow/hift 決定音色質感；先確認 llm 會講台語，再花時間調音色。

## 時間估算（訓練機：2 張 12GB VRAM）

| 工作 | 單卡 | 備註 |
|---|---|---|
| stage 1–2（embedding + token，onnx CPU/GPU 皆可） | 24h 音訊約 1–2h | onnx，不吃大 VRAM |
| stage 3 parquet | <10 min | |
| `--model llm` 500 step | 30–60 min | 估，待實測 |
| 一個可連續運行的視窗（約 19h） | 夠跑 P0+P1 | |

## 需要你決定

1. **資料放哪裡**：`data/raw/` 走 git-lfs？還是你開一個 private HF dataset 給我讀？（後者我比較方便抓，且不受 git 檔案大小限制）
2. ~~**SuíSiann 那筆 NC 授權**要不要用~~ — 2026-12-05 查證後不成立：官方授權書允許商業語音合成訓練（見 D11）。
3. **v1 輸入文字**：漢字（我建議）還是漢羅並列。
4. ~~要不要保留 Breeze TTS 2 當對照~~ → 已定：留著但**只當口味座標**。它只支援中英文、
   做不出台語，無法當評測基準（見 `docs/DECISIONS.md` 的 D5 更正）。
5. **新問題**：先做台語，還是先做「台灣腔國語」？後者同語言、只換口音，資料需求低一個數量級，
   而且同樣用 CosyVoice3（Apache-2.0）就能做出 Breeze 自架不能商用的那個東西。同一套管線，只是換資料。
