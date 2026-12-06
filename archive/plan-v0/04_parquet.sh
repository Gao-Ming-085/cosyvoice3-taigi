#!/usr/bin/env bash
# 官方三連：speaker embedding → speech token → parquet。
# 全部走官方 tools/，不要自己重發（欄位對不上 train.py 會讀不到）。
#
# 前置：
#   export COSYVOICE=/path/to/CosyVoice           # 官方 repo
#   export MODEL=$COSYVOICE/pretrained_models/Fun-CosyVoice3-0.5B
#   本腳本從 repo 根執行：bash scripts/04_parquet.sh
set -euo pipefail
COSYVOICE=${COSYVOICE:-CosyVoice}
MODEL=${MODEL:-$COSYVOICE/pretrained_models/Fun-CosyVoice3-0.5B}
KALDI=${KALDI:-data/kaldi}
SPLITS=${SPLITS:-"train dev test"}

[ -d "$COSYVOICE" ] || { echo "找不到官方 repo：$COSYVOICE（export COSYVOICE=…）"; exit 1; }
[ -f "$MODEL/campplus.onnx" ] || { echo "找不到 $MODEL/campplus.onnx，先 huggingface-cli download"; exit 1; }

cd "$COSYVOICE"
for x in $SPLITS; do
  src="$OLDPWD/$KALDI/$x"
  [ -d "$src" ] || { echo "跳過 $x（不存在）"; continue; }
  # 官方腳本用相對 --dir 路徑，所以直接把我們的目錄當工作目錄內容
  [ -f "$src/wav.scp" ] || { echo "跳過 $x（無 wav.scp）"; continue; }

  echo "=== [$x] stage1 speaker embedding ==="
  python tools/extract_embedding.py --dir "$src" --onnx_path "$MODEL/campplus.onnx"

  echo "=== [$x] stage2 speech token ==="
  python tools/extract_speech_token.py --dir "$src" --onnx_path "$MODEL/speech_tokenizer_v3.onnx"

  echo "=== [$x] stage3 parquet ==="
  mkdir -p "$src/parquet"
  python tools/make_parquet_list.py --num_utts_per_parquet 1000 --num_processes 8 \
      --src_dir "$src" --des_dir "$src/parquet"
done

# train.py 吃的是 data.list（parquet 檔清單）
for x in $SPLITS; do
  [ -f "$OLDPWD/$KALDI/$x/parquet/data.list" ] && cp "$OLDPWD/$KALDI/$x/parquet/data.list" "$OLDPWD/$KALDI/$x.data.list"
done
echo "完成。train.py 參數用：--train_data $KALDI/train.data.list --cv_data $KALDI/dev.data.list"
