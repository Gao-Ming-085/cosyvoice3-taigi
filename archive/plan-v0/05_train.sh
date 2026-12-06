#!/usr/bin/env bash
# CosyVoice3 SFT 包裝：12GB 友善預設 + 停機視窗自動接續。
#
# 為什麼要包一層（實查 cosyvoice/bin/train.py 與 utils/executor.py 得）：
#   * checkpoint 檔名是 epoch_{E}_whole.pt / epoch_{E}_step_{S}.pt，**沒有 latest.pt**，
#     所以接續要自己找最新的檔；train.py 的 --checkpoint 會連 epoch/step 一起還原。
#   * 訓練機有固定停機時段，run.sh 沒有 deadline 概念 → 這裡在視窗結束前
#     先發 SIGTERM 讓它停在 batch 邊界，下次開機自動接續。
#   * 官方 conf 的 use_spk_embedding: False，註解寫 sft 要改 True；不改音色條件會失效。
#
# 用法：
#   export COSYVOICE=/path/to/CosyVoice
#   bash scripts/05_train.sh llm                 # 跑一轮就停
#   DEADLINE=23:50 MAX_FRAMES=2000 bash scripts/05_train.sh llm --loop
set -euo pipefail
MODEL_PART=${1:-llm}                 # llm | flow | hifigan
LOOP=${2:-}
COSYVOICE=${COSYVOICE:-CosyVoice}
MODEL=${MODEL:-$COSYVOICE/pretrained_models/Fun-CosyVoice3-0.5B}
KALDI=${KALDI:-data/kaldi}
GPUS=${GPUS:-0}                       # 多卡："0,1"
MAX_FRAMES=${MAX_FRAMES:-2000}        # 官方預設；12GB OOM 再降 1500→1000
MAX_EPOCH=${MAX_EPOCH:-200}
ACCUM=${ACCUM:-2}
NUM_WORKERS=${NUM_WORKERS:-2}
PREFETCH=${PREFETCH:-100}
DEADLINE=${DEADLINE:-}                # 例 "23:50"（本地時間，HH:MM）
EXP=${EXP:-exp/cosyvoice3_taigi}

[ -d "$COSYVOICE" ] || { echo "找不到官方 repo：$COSYVOICE"; exit 1; }
[ -f "$MODEL/$MODEL_PART.pt" ] || { echo "找不到 $MODEL/$MODEL_PART.pt"; exit 1; }
TRAIN_LIST=${TRAIN_LIST:-$KALDI/train.data.list}
CV_LIST=${CV_LIST:-$KALDI/dev.data.list}
[ -f "$TRAIN_LIST" ] || { echo "找不到 $TRAIN_LIST，先跑 scripts/04_parquet.sh"; exit 1; }

cd "$COSYVOICE"
CONF_DIR="$PWD/examples/libritts/cosyvoice3/conf"
MY_CONF="$PWD/conf_taigi_${MODEL_PART}.yaml"
mkdir -p conf_taigi
# 覆寫：use_spk_embedding→True、max_frames_in_batch、max_epoch、accum_grad
python3 - "$CONF_DIR/cosyvoice3.yaml" "$MY_CONF" "$MAX_FRAMES" "$MAX_EPOCH" "$ACCUM" <<'PY'
import sys, re
src, dst, mf, me, ag = sys.argv[1:6]
s = open(src, encoding='utf-8').read()
s = s.replace("use_spk_embedding: False", "use_spk_embedding: True")   # 官方註解：sft 要 True
s = re.sub(r"max_frames_in_batch:\s*\d+", f"max_frames_in_batch: {mf}", s)
s = re.sub(r"max_epoch:\s*\d+", f"max_epoch: {me}", s)
s = re.sub(r"accum_grad:\s*(\d+)(?!\s*#)", f"accum_grad: {ag}", s, count=1)  # 只改 llm 段
open(dst, 'w', encoding='utf-8').write(s)
print(f"conf → {dst}  (max_frames={mf}, max_epoch={me}, accum_grad={ag}, use_spk_embedding=True)")
PY

deadline_epoch() {
  [ -z "$DEADLINE" ] && return 0
  python3 -c "
import datetime,sys
h,m=map(int,'$DEADLINE'.split(':'))
now=datetime.datetime.now()
t=now.replace(hour=h,minute=m,second=0,microsecond=0)
if t<=now: t+=datetime.timedelta(days=1)
print(int(t.timestamp()))"
}

find_resume() {
  ls -1t "$EXP/$MODEL_PART"/torch_ddp/epoch_*.pt 2>/dev/null | head -1 || true
}

run_once() {
  local ck="$1" tag="$2"
  echo "=== [$MODEL_PART] $tag  checkpoint=$ck ==="
  CUDA_VISIBLE_DEVICES="$GPUS" torchrun \
    --nnodes=1 --nproc_per_node=$(echo "$GPUS" | awk -F, '{print NF}') \
    --rdzv_id=1987 --rdzv_backend=c10d --rdzv_endpoint="localhost:1235" \
    cosyvoice/bin/train.py \
    --train_engine torch_ddp \
    --config "$MY_CONF" \
    --train_data "$TRAIN_LIST" --cv_data "$CV_LIST" \
    --qwen_pretrain_path "$MODEL/CosyVoice-BlankEN" \
    --onnx_path "$MODEL" \
    --model "$MODEL_PART" \
    --checkpoint "$ck" \
    --model_dir "$PWD/$EXP/$MODEL_PART/torch_ddp" \
    --tensorboard_dir "$PWD/tensorboard/$MODEL_PART" \
    --ddp.dist_backend nccl \
    --num_workers "$NUM_WORKERS" --prefetch "$PREFETCH" \
    --pin_memory --use_amp
}

mkdir -p "$EXP/$MODEL_PART/torch_ddp"
DE=$(deadline_epoch); DE=${DE:-0}
if [ -n "$LOOP" ]; then
  while :; do
    CK=$(find_resume); [ -z "$CK" ] && CK="$MODEL/$MODEL_PART.pt"
    NOW=$(date +%s)
    if [ "$DE" -gt 0 ] && [ $((DE - NOW)) -lt 300 ]; then
      echo "距停機不足 5 分鐘，睡到 $DEADLINE 後再接續…"; sleep $((DE - NOW + 60)); continue
    fi
    # 留 4 分鐘緩衝：到點先發 TERM 讓它停在 batch 邊界，60s 後才 KILL
    DUR=$(( NOW < DE ? DE - NOW - 240 : 0 ))
    if [ "$DUR" -gt 0 ]; then
      timeout -k 60 "$DUR" setsid bash -c "$(declare -f run_once); \
        COSYVOICE='$COSYVOICE' MODEL='$MODEL' KALDI='$KALDI' EXP='$EXP' \
        MODEL_PART='$MODEL_PART' GPUS='$GPUS' MY_CONF='$MY_CONF' \
        TRAIN_LIST='$TRAIN_LIST' CV_LIST='$CV_LIST' NUM_WORKERS='$NUM_WORKERS' \
        PREFETCH='$PREFETCH' run_once \"$CK\" \"run (上限 ${DUR}s)\"" || true
    else
      run_once "$CK" "run (無上限)"
    fi
    [ "$DE" -eq 0 ] && break
  done
else
  CK=$(find_resume); [ -z "$CK" ] && CK="$MODEL/$MODEL_PART.pt"
  run_once "$CK" "single"
fi
echo "完成。checkpoint 在 $COSYVOICE/$EXP/$MODEL_PART/torch_ddp/"
echo "下一步：python cosyvoice/bin/average_model.py --dst_model $EXP/$MODEL_PART/$MODEL_PART.pt \\"
echo "          --src_path $EXP/$MODEL_PART/torch_ddp --num 5 --val_best"
