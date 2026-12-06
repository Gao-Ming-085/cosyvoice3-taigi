#!/bin/bash
CV_ROOT="${CV_ROOT:-$HOME/cv}"
ARCHIVE="${ARCHIVE:-$HOME/cv-ckpt}"
# 只保留最新的 1 個 deepspeed 檢查點（每個 6.6GB，內接碟只有 160G）。
# 刪除前先把模型權重（約 966MB）存底到外接碟 $ARCHIVE/cv-ckpt，
# 這樣每個 epoch 的權重都留得下來（之前只留最新，結果最佳 epoch 被刪掉）。
# 外接碟不可寫時：空間還夠就先不刪、下輪再試；剩不到 8G 就照刪（訓練不中斷優先）。
D=$CV_ROOT/CosyVoice/examples/suisiann/cosyvoice3/exp/suisiann
ARC=$ARCHIVE/cv-ckpt
LOG=$CV_ROOT/prune.log
say(){ echo "$(date "+%F %H:%M") $*" >> "$LOG"; }
while true; do
  for m in llm flow hift; do
    L=$D/$m/deepspeed
    [ -d "$L" ] || continue
    ls -1dt $L/epoch_*/ 2>/dev/null | sed "s:/\$::" | tail -n +2 | while read -r p; do
      b=$(basename "$p"); f="$p/mp_rank_00_model_states.pt"; ok=0
      if [ -f "$f" ] && mkdir -p "$ARC" 2>/dev/null && [ -w "$ARC" ]; then
        out="$ARC/${m}_${b}.pt"
        if [ -f "$out" ]; then
          ok=1
        elif cp "$f" "$out.tmp" && mv "$out.tmp" "$out"; then
          ok=1
          ep=${b#epoch_}; ep=${ep%%_*}
          line=$(grep -E "Epoch $ep Step .* CV info" "$L/rank0.log" 2>/dev/null | tail -1)
          loss=$(echo "$line" | grep -oE "loss [0-9.]+" | head -1 | cut -d" " -f2)
          acc=$(echo "$line" | grep -oE "acc [0-9.]+" | head -1 | cut -d" " -f2)
          echo "$m,$ep,$b,$loss,$acc,$(date +%FT%T)" >> "$ARC/cv_curve.csv"
          say "已存底 ${m}_${b} (cv loss=$loss acc=$acc)"
        else
          rm -f "$out.tmp"; say "存底失敗 ${m}_${b}"
        fi
      fi
      free=$(df -BG --output=avail / | tail -1 | tr -dc "0-9")
      if [ "$ok" = "1" ] || [ "${free:-0}" -lt 8 ]; then
        rm -rf "$p" && say "刪除 $m/$b（存底=$ok，內接碟剩 ${free}G）"
      else
        say "暫不刪除 $m/$b：存底未成功但剩 ${free}G 仍安全"
      fi
    done
  done
  sleep 60
done
