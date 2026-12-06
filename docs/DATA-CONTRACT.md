# 官方資料格式（實查，非推測）

查證日期 2026-12-03。來源：`QwenAudio/CosyVoice` main 分支（`FunAudioLLM/CosyVoice` 已 301 搬到這裡，Apache-2.0，24,606 stars）。

## 1. 官方微調入口

`examples/libritts/cosyvoice3/run.sh`，stage：

| stage | 動作 | 指令 |
|---|---|---|
| -1 | 下載 | `local/download_and_untar.sh` |
| 0 | 產 Kaldi 四檔 | `local/prepare_data.py --src_dir … --des_dir data/$x --instruct "You are a helpful assistant.<\|endofprompt\|>"` |
| 1 | 說話者向量 | `tools/extract_embedding.py --dir data/$x --onnx_path $model/campplus.onnx` |
| 2 | 離散語音 token | `tools/extract_speech_token.py --dir data/$x --onnx_path $model/speech_tokenizer_v3.onnx` |
| 3 | parquet | `tools/make_parquet_list.py --num_utts_per_parquet 1000 --src_dir data/$x --des_dir data/$x/parquet` |
| 5 | 訓練 | `torchrun … cosyvoice/bin/train.py --model {llm,flow,hifigan}` |
| 6 | 模型平均 | `cosyvoice/bin/average_model.py --num 5 --val_best` |
| 7 | 匯出 | `export_jit.py` / `export_onnx.py` |

**注意**：`examples/libritts/cosyvoice3/local` 在 git tree 裡是 **symlink（mode 120000）指向 `../cosyvoice/local`**，不是實體目錄。所以 `prepare_data.py` 只有一份（在 `examples/libritts/cosyvoice/local/`）。自己 clone 後若 symlink 沒解開，stage 0 會找不到腳本 — 本倉的 `03_kaldi.py` 直接產出四檔，繞開這個問題。

run.sh 註解寫：「embedding/token extraction is not necessary now as we support online feature extraction, but training speed will be influenced」→ 可以跳過 stage 1–2，但會慢。**建議照跑**，因為離線 token 用的就是 `speech_tokenizer_v3.onnx`，跟線上同一個。

## 2. Kaldi 四檔 + instruct

`local/prepare_data.py` 產出（每行 `key value`）：

```
wav.scp     utt1 /abs/path/utt1.wav
text        utt1 彼號無講了
utt2spk     utt1 spk01
spk2utt     spk01 utt1 utt2 utt3
instruct    utt1 You are a helpful assistant.<|endofprompt|>   # 僅當 --instruct 非空
```

`utt` 取 wav 檔名去 `.wav`；`spk` 取 `utt.split('_')[0]` — **所以檔名前綴就是說話者 ID**，我們的管線靠這個決定說話者切分。

## 3. parquet 欄位（`tools/make_parquet_list.py`）

```
utt              str
audio_data       bytes    # 整個 wav 檔的 raw bytes（不是 PCM，含 header）
wav              str
text             str
spk              str
utt_embedding    list     # campplus，可選
spk_embedding    list     # 可選
speech_token     list     # speech_tokenizer_v3，可選
instruct         str      # 可選
reject_speech_token      # 僅 --dpo
```

`audio_data` 是**原始 wav bytes** → 代表取樣率/位元深度在 parquet 裡是自帶的，但仍應統一重採到 24kHz（yaml `sample_rate: 24000`）。

## 4. 訓練設定（`examples/libritts/cosyvoice3/conf/cosyvoice3.yaml`）

```yaml
sample_rate: 24000
llm_input_size: 896          # → 0.5B 級
llm: !new:cosyvoice.llm.llm.CosyVoice3LM
qwen_pretrain_path: …/CosyVoice-BlankEN    # tokenizer 也是 Qwen BPE
batch:
  batch_type: 'dynamic'
  max_frames_in_batch: 2000
  use_spk_embedding: False   # ← 官方註解：change to True during sft
llm train conf:
  max_epoch: 200
  accum_grad: 2
```

`train.py` 的 `--model` 一次只練一個元件（`llm` → `flow` → `hifigan` 分開跑），`--use_amp` 開混合精度，DDP backend nccl。

## 5. 官方可用的 instruct 控制

`cosyvoice/utils/common.py` 的 `instruct_list`（擷取重點）：

```
You are a helpful assistant. 请用闽南话表达。<|endofprompt|>     ← 本專案主軸
You are a helpful assistant. 请用广东话表达。<|endofprompt|>
… 共 17 種方言 …
Please say a sentence as loudly as possible. / in a very soft voice.
請用尽可能慢/快地语速说一句话。  請非常開心/傷心/生氣地說一句話。
小豬佩奇風格 / 機器人方式
```

**這是整個換模型決策的地基**：基底模型已經被教過「閩南話」這個標籤，微調是在既有分布上做對齊與音色固定，不是從零學一門語言。

## 6. 模型檔清單（`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`）

```
llm.pt  llm.rl.pt  flow.pt  hift.pt
campplus.onnx  speech_tokenizer_v3.onnx  speech_tokenizer_v3.batch.onnx
cosyvoice3.yaml  config.json  configuration.json
flow.decoder.estimator.fp32.onnx
CosyVoice-BlankEN/{config,generation_config,tokenizer_config}.json, vocab.json, merges.txt, model.safetensors
```

`llm.pt` 是 SFT 起點，`llm.rl.pt` 是 RL 版 — **微調從 `llm.pt` 開始**（官方 run.sh 傳 `$pretrained_model_dir/$model.pt`）。
