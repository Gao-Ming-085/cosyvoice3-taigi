#!/bin/bash
CV_ROOT="${CV_ROOT:-$HOME/cv}"
ARCHIVE="${ARCHIVE:-$HOME/cv-ckpt}"
# 每個 epoch 把模型權重（966MB）存一份到外接碟，並記錄 dev loss 曲線。
# 動機：清理常駐只留最新 1 份，結果最佳 epoch 被刪掉。這裡把每個 epoch 都留底。
ARC=$ARCHIVE/cv-ckpt
SRC=$CV_ROOT/CosyVoice/examples/suisiann/llm/deepspeed
LOG=$SRC/rank0.log
mkdir -p "$ARC" || { echo "寫不进 $ARC（外接碟未掛或未給 uid）"; exit 1; }
while true; do
  for d in "$SRC"/epoch_*/; do
    [ -d "$d" ] || continue
    b=$(basename "$d"); ep=${b#epoch_}; ep=${ep%%_*}
    f="$d/mp_rank_00_model_states.pt"
    [ -f "$f" ] || continue
    out="$ARC/llm_epoch_$ep.pt"
    [ -f "$out" ] && continue
    s1=$(stat -c %s "$f" 2>/dev/null); sleep 8; s2=$(stat -c %s "$f" 2>/dev/null)
    [ -n "$s1" ] && [ "$s1" = "$s2" ] || continue
    if cp "$f" "$out.tmp" && mv "$out.tmp" "$out"; then
      line=$(grep -E "Epoch $ep Step .* CV info" "$LOG" | tail -1)
      loss=$(echo "$line" | grep -oE "loss [0-9.]+" | head -1 | cut -d" " -f2)
      acc=$(echo "$line" | grep -oE "acc [0-9.]+" | head -1 | cut -d" " -f2)
      echo "$ep,$loss,$acc,$(date +%FT%T)" >> "$ARC/cv_curve.csv"
      echo "$(date "+%F %T") archived epoch $ep (cv loss $loss acc $acc)" >> "$ARC/archive.log"
    else
      rm -f "$out.tmp"
    fi
  done
  sleep 60
done
