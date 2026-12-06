#!/usr/bin/env python3
"""產出 CosyVoice3 官方要的 Kaldi 四檔 + instruct，並把音訊統一成 24kHz 單聲道 PCM16。

輸出：
  data/kaldi/{train,dev,test}/{wav.scp,text,utt2spk,spk2utt,instruct}
  data/kaldi/wav24/{split}/{utt}.wav

三個實查得來的講究處：
  1. 官方 prepare_data.py 用 `utt.split('_')[0]` 當說話者 ID。我們把檔名做成
     `{spk}_{seq:05d}`，讓這個約定剛好成立，之後跑官方 tools 不會錯亂。
  2. parquet 的 audio_data 是「整個 wav 檔的 raw bytes」，所以這裡一定要真的
     重採到 24kHz（yaml sample_rate: 24000），否則訓練端會拿到錯取樣率。
  3. instruct 用官方 instruct_list 裡的「请用闽南话表达」，不是 run.sh 給
     LibriTTS 的英文預設。這是台語對齊的開關。

用法：
  python scripts/03_kaldi.py --in data/processed/manifest.clean.csv \
      --out data/kaldi --sr 24000 [--workers 4]
"""
from __future__ import annotations
import argparse, csv, io, json, os, sys, tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

INSTRUCT_DEFAULT = "You are a helpful assistant. 请用闽南话表达。<|endofprompt|>"

try:
    import numpy as np
    import soundfile as sf
except Exception as e:
    sys.exit(f"需要 numpy + soundfile：pip install numpy soundfile（{e}）")


def load_audio_bytes(blob):
    data, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    return data, sr


def load_audio(path_spec):
    """path_spec 可以是實體路徑、'x.tar::member'、或 'x.parquet::i'（後者需 --blob-dir）。"""
    if "::" in path_spec:
        head, member = path_spec.split("::", 1)
        p = Path(head)
        if not p.is_absolute():
            sys.exit(f"tar/parquet 參考需要絕對路徑：{path_spec}")
        if p.suffix == ".tar":
            with tarfile.open(p, "r:") as tf:
                fh = tf.extractfile(member)
                if fh is None:
                    raise FileNotFoundError(path_spec)
                return load_audio_bytes(fh.read())
        raise ValueError(f"不支援的容器：{path_spec}")
    data, sr = sf.read(str(path_spec), dtype="float32", always_2d=True)
    return data, sr


def resample(x, sr_in, sr_out):
    """x: (T, C) → (T', 1)。優先 scipy 多相，退化成線性插值時會警告。"""
    if sr_in == sr_out:
        return x
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sr_in), int(sr_out))
        y = resample_poly(x.T, sr_out // g, sr_in // g, axis=1).T
        return y.astype("float32")
    except Exception:
        if not getattr(resample, "_warned", False):
            print("警告：scipy 不可用，改用線性插值（品質較差，建議 pip install scipy）",
                  file=sys.stderr)
            resample._warned = True
        n = int(round(x.shape[0] * sr_out / sr_in))
        xi = np.linspace(0.0, 1.0, x.shape[0])
        xo = np.linspace(0.0, 1.0, n)
        return np.stack([np.interp(xo, xi, x[:, c]) for c in range(x.shape[1])], 1).astype("float32")


def to_mono_peak(x, target_peak=0.95):
    y = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-6 and peak != 0:
        y = y * (target_peak / peak) if peak > target_peak else y
    return np.clip(y, -1.0, 1.0)


def write_wav(path, y, sr):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, subtype="PCM_16")


def _worker(job):
    utt, spec, spk, text, dst, sr_out, instruct = job
    try:
        data, sr_in = load_audio(spec)
        y = to_mono_peak(resample(data, sr_in, sr_out))
        if y.size < int(sr_out * 0.05):
            return utt, None, "too_short_after_resample"
        write_wav(dst, y, sr_out)
        return utt, dst, None
    except Exception as e:
        return utt, None, f"{type(e).__name__}:{e}"


def sanitize_spk(s):
    s = "".join(c if c.isalnum() else "_" for c in str(s)).strip("_").lower()
    return s or "unknown"


def speaker_disjoint_split(rows, dev_ratio, test_ratio, seed):
    """以「說話者」為單位切分，避免同一人在 train 與 test 都出現（會灌水）。

    但最小單位是「一個人」時比例就沒意義了：只有 3 個人時，各切 5% 的請求
    會變成 1/3、1/3、1/3；只有 1 個人時會把**全部**丟進 test，train 直接空掉
    — 單說話者 SFT（我們的 P1）正好踩這條。所以說話者太少時改成以句子為單位切。
    """
    import random
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["spk"]].append(r)
    if len(by_spk) < 8:
        print(f"警告：只有 {len(by_spk)} 位說話者，改採「以句子為單位」隨機切分"
              f"（說話者不相交的切分在這種規模下沒有意義，且可能把 train 切空）。"
              f"\n      這代表 dev/test 與 train 有同一人的聲音，測試分數會偏高 —"
              f" 單音色 SFT 這是常態，但別拿它跟多說話者結果比。", file=sys.stderr)
        rnd = random.Random(seed)
        idx = list(range(len(rows)))
        rnd.shuffle(idx)
        n_test = max(1, int(len(rows) * test_ratio))
        n_dev = max(1, int(len(rows) * dev_ratio))
        assign = {}
        for i, r in enumerate(rows):
            assign[r["spk"]] = assign.get(r["spk"], "train")
        for i in idx[:n_test]:
            rows[i]["_split"] = "test"
        for i in idx[n_test:n_test + n_dev]:
            rows[i]["_split"] = "dev"
        for r in rows:
            r.setdefault("_split", "train")
        return {r["spk"]: None for r in rows}   # 佔位，實際看 _split
    hours = {s: sum(float(r["dur_s"]) for r in v if r["dur_s"] != "") for s, v in by_spk.items()}
    spks = sorted(by_spk, key=lambda s: -hours[s])
    random.Random(seed).shuffle(spks)
    total = sum(hours.values()) or 1.0
    dev_t, test_t = total * dev_ratio, total * test_ratio
    dev_h = test_h = 0.0
    assign = {}
    for s in spks:
        if test_h < test_t:
            assign[s] = "test"; test_h += hours[s]
        elif dev_h < dev_t:
            assign[s] = "dev"; dev_h += hours[s]
        else:
            assign[s] = "train"
    return assign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sr", type=int, default=24000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spk", default=None, help="只取某個說話者（單音色 SFT 用）")
    ap.add_argument("--spk-min-hours", type=float, default=0.0,
                    help="丟掉總時數低於此值的說話者")
    ap.add_argument("--instruct", default=INSTRUCT_DEFAULT)
    ap.add_argument("--dev-ratio", type=float, default=0.05)
    ap.add_argument("--test-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true", help="只排檔名與切分，不寫音訊")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.inp, encoding="utf-8")))
    if not rows:
        sys.exit("manifest 是空的")
    for r in rows:
        r["spk"] = sanitize_spk(r["spk"])
    if a.spk:
        rows = [r for r in rows if r["spk"] == sanitize_spk(a.spk)]
        print(f"--spk 過濾後剩 {len(rows)} 筆")
    if a.spk_min_hours > 0:
        h = defaultdict(float)
        for r in rows:
            if r["dur_s"] != "":
                h[r["spk"]] += float(r["dur_s"])
        rows = [r for r in rows if h[r["spk"]] / 3600 >= a.spk_min_hours]
        print(f"--spk-min-hours 過濾後剩 {len(rows)} 筆")

    # 切分：既有 split 有意義就沿用，否則以說話者為單位重切
    present = {r["split"] for r in rows}
    if {"train", "dev"} <= present or {"train", "test"} <= present:
        assign = {r["spk"]: (r["split"] if r["split"] in ("train", "dev", "test") else "train")
                  for r in rows}
        mode = "沿用來源 split"
    else:
        nspk = len({r["spk"] for r in rows})
        assign = speaker_disjoint_split(rows, a.dev_ratio, a.test_ratio, a.seed)
        if any(r.get("_split") is not None for r in rows) or nspk < 8:
            mode = f"以句子為單位隨機切（說話者只有 {nspk} 位，不相交切分無意義）"
        else:
            mode = f"以說話者為單位重切（dev {a.dev_ratio}, test {a.test_ratio}）"

    out = Path(a.out).expanduser().resolve()
    jobs, by_split = [], defaultdict(list)
    seq = defaultdict(int)
    for r in sorted(rows, key=lambda r: (r["spk"], r["utt"])):
        spk = r["spk"]
        seq[spk] += 1
        utt = f"{spk}_{seq[spk]:05d}"          # 讓官方 utt.split('_')[0] == spk
        split = r.get("_split") or assign[spk]
        dst = out / "wav24" / split / f"{utt}.wav"
        jobs.append((utt, r["wav"], spk, r["text"], str(dst), a.sr, a.instruct))
        by_split[split].append((utt, str(dst), spk, r["text"], a.instruct, r["wav"]))

    failed = []
    if not a.dry_run:
        with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for utt, dst, err in ex.map(_worker, jobs, chunksize=16):
                if err:
                    failed.append({"utt": utt, "reason": err})
        ok = {j[0] for j in jobs} - {f["utt"] for f in failed}
    else:
        ok = {j[0] for j in jobs}

    for split, items in by_split.items():
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        items = [it for it in items if it[0] in ok]
        with open(d / "wav.scp", "w", encoding="utf-8") as fw, \
             open(d / "text", "w", encoding="utf-8") as ft, \
             open(d / "utt2spk", "w", encoding="utf-8") as fu, \
             open(d / "instruct", "w", encoding="utf-8") as fi, \
             open(d / "utt2orig.tsv", "w", encoding="utf-8") as fo:
            spk2utt = defaultdict(list)
            for utt, wav, spk, text, ins, orig in items:
                fw.write(f"{utt} {wav}\n"); ft.write(f"{utt} {text}\n")
                fu.write(f"{utt} {spk}\n"); fi.write(f"{utt} {ins}\n")
                fo.write(f"{utt}\t{orig}\n")
                spk2utt[spk].append(utt)
            with open(d / "spk2utt", "w", encoding="utf-8") as fs:
                for spk, us in spk2utt.items():
                    fs.write(f"{spk} {' '.join(us)}\n")

    rep = {"split_mode": mode, "sr": a.sr, "instruct": a.instruct,
           "splits": {k: len([i for i in v if i[0] in ok]) for k, v in by_split.items()},
           "speakers": len({r['spk'] for r in rows}),
           "failed": len(failed), "out": str(out)}
    (out / "kaldi_report.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "kaldi_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    if failed:
        (out / "kaldi_failed.json").write_text(json.dumps(failed[:2000], ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if failed:
        print(f"\n有 {len(failed)} 筆轉檔失敗，明細：{out}/kaldi_failed.json", file=sys.stderr)


if __name__ == "__main__":
    main()
