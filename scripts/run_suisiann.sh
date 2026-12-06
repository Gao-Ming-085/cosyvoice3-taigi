#!/bin/bash
CV_ROOT="${CV_ROOT:-$HOME/cv}"
ARCHIVE="${ARCHIVE:-$HOME/cv-ckpt}"
# SuíSiann 台語 SFT：正式流程（llm -> flow -> hifigan）
# 這台的 hostname「兩張 12GB 卡」解析到無效位址 0.0.11.254，torchrun/torchelastic 會把
# MASTER_ADDR 設成 hostname 而卡死，所以手動起 rank、把 MASTER_ADDR 釘 127.0.0.1。
set -e
cd "$(dirname "$0")"
. ./path.sh
CV=$CV_ROOT/CosyVoice
pretrained_model_dir=$CV/pretrained_models/Fun-CosyVoice3-0.5B
PY=$CV_ROOT/cv3/bin/python
export OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
START=${1:-5}; STOP=${2:-5}
mkdir -p exp/suisiann data

if [ $START -le 3 ] && [ $STOP -ge 3 ]; then
  for x in train dev; do
    mkdir -p data/$x/parquet
    $PY $CV/tools/make_parquet_list.py --num_utts_per_parquet 1000 \
      --num_processes 4 --src_dir data/$x --des_dir data/$x/parquet
  done
  cat data/train/parquet/data.list > data/train.data.list
  cat data/dev/parquet/data.list > data/dev.data.list
  echo "parquet 完成"
fi

if [ $START -le 5 ] && [ $STOP -ge 5 ]; then
  for model in $MODELS; do
    D=exp/suisiann/$model/deepspeed; mkdir -p $D
    echo "=== 訓練 $model ==="
    for i in 0 1; do
      CUDA_VISIBLE_DEVICES=$i RANK=$i LOCAL_RANK=0 WORLD_SIZE=2 \
      MASTER_ADDR=127.0.0.1 MASTER_PORT=29517 \
      $PY $CV/cosyvoice/bin/train.py \
        --train_engine deepspeed \
        --config conf/cosyvoice3.yaml \
        --train_data data/train.data.list \
        --cv_data data/dev.data.list \
        --qwen_pretrain_path $pretrained_model_dir/CosyVoice-BlankEN \
        --onnx_path $pretrained_model_dir \
        --model $model \
        --checkpoint $pretrained_model_dir/$model.pt \
        --model_dir $(pwd)/$D \
        --tensorboard_dir $(pwd)/tensorboard/suisiann/$model \
        --ddp.dist_backend nccl \
        --num_workers 2 --prefetch 4 \
        --pin_memory --use_amp \
        --deepspeed_config ./conf/ds_stage2.json \
        --deepspeed.save_states model+optimizer \
        > $D/rank$i.log 2>&1 &
    done
    wait
    echo "=== $model 訓練結束 ==="
  done
fi

if [ $START -le 6 ] && [ $STOP -ge 6 ]; then
  for model in $MODELS; do
    D=exp/suisiann/$model/deepspeed
    $PY $CV/cosyvoice/bin/average_model.py --dst_model $(pwd)/$D/${model}.pt \
      --src_path $(pwd)/$D --num 5 --val_best
  done
fi
