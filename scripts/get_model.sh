#!/bin/sh
# 取回 epoch 17 的 LLM 權重（25 片）並驗證後組合成單檔。
# 用法：sh scripts/get_model.sh [輸出目錄，預設目前目錄]
set -e
REPO=Gao-Ming-085/cosyvoice3-taigi
TAG=v0.1-epoch17
EXPECT=336f5c3167f3ebbb8f9de871714d04542a15f56989da4b67ea2bff660dac8538
OUT=${1:-.}
mkdir -p "$OUT" && cd "$OUT"
command -v gh >/dev/null || { echo "需要 gh CLI（或自行用瀏覽器下載 $TAG 的 25 個 llm17_p*.pt 與 PIECES.sha256）"; exit 1; }
gh release download "$TAG" --repo "$REPO" --pattern 'llm17_p*.pt' --clobber
gh release download "$TAG" --repo "$REPO" --pattern 'PIECES.sha256' --clobber
sha256sum -c PIECES.sha256
cat $(ls llm17_p*.pt | sort) > llm_epoch_17_whole.pt
got=$(sha256sum llm_epoch_17_whole.pt | awk '{print $1}')
[ "$got" = "$EXPECT" ] || { echo "整檔 sha256 不符（$got）→ 檔案損壞，別用"; exit 1; }
echo "OK：llm_epoch_17_whole.pt（$(stat -c %s llm_epoch_17_whole.pt) bytes）sha256 相符"
echo "放進 pretrained_models/Fun-CosyVoice3-0.5B/ 後用 scripts/genab.py 的載入方式覆蓋 llm"
