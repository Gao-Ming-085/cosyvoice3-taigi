#!/usr/bin/env python3
"""合成測試矩陣：(文字 × instruct × 模型) 一次跑完，方便 A/B 聽。

重點：微調後要把模型目錄指向**自己 merge 過的權重**（官方 run.sh stage 6 產物），
不是原 pretrained 目錄。--model-dir 就是幹這個的。

評測**不要用 Whisper** — 它沒有台語，會把台語硬轉成國語漢字，WER 失真。
用本地現成的台語 ASR 服務轉錄後算 CER，或乾脆人工 20 句。

用法：
  python scripts/06_infer.py --model-dir exp/merged --prompt-wav ref.wav \
      --prompt-text "_reference 講的那句話_" --out eval_out
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from pathlib import Path

# 官方 cosyvoice/utils/common.py 的 instruct_list 節錄（台語主軸放最前）
INSTRUCTS = {
    "minnan":  "You are a helpful assistant. 请用闽南话表达。<|endofprompt|>",
    "plain":   "You are a helpful assistant.<|endofprompt|>",
    "slow":    "You are a helpful assistant. 请用尽可能慢地语速说一句话。<|endofprompt|>",
    "loud":    "You are a helpful assistant. Please say a sentence as loudly as possible.<|endofprompt|>",
    "happy":   "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>",
}

DEFAULT_TEXTS = [
    "台語無代誌。",
    "今仔日天氣真好，欲出去行行無？",
    "彼號……我講你聽，這个物件是咱台語叫作「媠」。",
    "無講了，先來食茶。",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="微調後 merge 的模型目錄")
    ap.add_argument("--prompt-wav", required=True, help="零樣本參照音檔（決定音色）")
    ap.add_argument("--prompt-text", default="", help="參照音檔講的內容")
    ap.add_argument("--text", action="append", default=None, help="可重複；不給就用內建測試句")
    ap.add_argument("--text-file", default=None, help="一行一句")
    ap.add_argument("--instructs", default="minnan,plain",
                    help=f"逗號分隔，可選 {','.join(INSTRUCTS)}")
    ap.add_argument("--out", default="eval_out")
    a = ap.parse_args()

    texts = a.text or []
    if a.text_file:
        texts += [l.strip() for l in open(a.text_file, encoding="utf-8") if l.strip()]
    texts = texts or DEFAULT_TEXTS
    keys = [k.strip() for k in a.instructs.split(",") if k.strip()]
    for k in keys:
        if k not in INSTRUCTS:
            sys.exit(f"不認識的 instruct：{k}（可選 {list(INSTRUCTS)}）")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    try:
        import torch, torchaudio
        from cosyvoice.cli.cosyvoice import AutoModel
    except Exception as e:
        sys.exit(f"載入 CosyVoice 失敗（要在官方 repo 環境裡跑）：{e}")

    print(f"載入模型：{a.model_dir}")
    cosyvoice = AutoModel(model_dir=a.model_dir)
    rows = []
    for key in keys:
        ins = INSTRUCTS[key]
        for i, t in enumerate(texts, 1):
            name = f"{key}_{i:02d}"
            try:
                # instruct2 走「指令 + 參照音色」；要純零樣本對照就用 key=plain
                got = cosyvoice.inference_instruct2(t, ins, a.prompt_wav, stream=False)
                wav = next(got)["tts_speech"]
                p = out / f"{name}.wav"
                torchaudio.save(str(p), wav, cosyvoice.sample_rate)
                rows.append({"id": name, "instruct": key, "text": t, "wav": str(p),
                             "dur_s": round(wav.shape[-1] / cosyvoice.sample_rate, 3),
                             "error": ""})
                print(f"  ✓ {name}  {t}")
            except Exception as e:
                rows.append({"id": name, "instruct": key, "text": t, "wav": "",
                             "dur_s": "", "error": f"{type(e).__name__}: {e}"})
                print(f"  ✗ {name}  {e}", file=sys.stderr)

    with open(out / "grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "instruct", "text", "wav", "dur_s", "error"])
        w.writeheader(); w.writerows(rows)
    (out / "meta.json").write_text(json.dumps({
        "model_dir": a.model_dir, "prompt_wav": a.prompt_wav,
        "prompt_text": a.prompt_text, "instructs_used": {k: INSTRUCTS[k] for k in keys},
        "note": "評測請用台語 ASR 算 CER，勿用 Whisper"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n輸出 {len(rows)} 筆 → {out}/grid.csv")
    print("下一步：把 wav 丟給 ASR 轉錄，再跟 text 欄算 CER；並人工聽 20 句記「是不是台語」。")


if __name__ == "__main__":
    main()
