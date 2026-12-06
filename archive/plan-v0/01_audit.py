#!/usr/bin/env python3
"""盤點原始台語語料 → 統一中繼清單 manifest.csv + audit.json + reject.csv。

自動偵測佈局（可混雜）：
  common-voice : *.tsv(validated/dev/test/train) + clips/
  parquet      : *.parquet 含 audio 欄（bytes 或 {'bytes':…}）
  webdataset   : *.tar 內 {key}.wav + {key}.txt|.json
  flat         : *.wav 旁掛同名 .txt，或另給 --meta 對照檔

manifest.csv 欄位：utt,wav,text,spk,dur_s,sr,ch,split,src
用法：python scripts/01_audit.py --src data/raw --out data/processed [--meta m.tsv] [--limit 500]
"""
from __future__ import annotations
import argparse, csv, io, json, os, sys, tarfile, wave
from collections import Counter, defaultdict
from pathlib import Path

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}
try:
    import soundfile as sf
except Exception:
    sf = None

TEXT_KEYS = ["text", "sentence", "漢字", "txt", "transcript", "transcription"]
SPK_KEYS = ["client_id", "speaker", "spk", "spk_id", "來源", "speaker_id", "uid"]
DUR_KEYS = ["length", "dur", "duration", "長短"]
PATH_KEYS = ["path", "audio", "file", "音檔", "wav", "wav_path", "audio_path"]
SPLIT_KEYS = ["split", "seg"]


def pick(row, keys):
    for k in keys:
        if row.get(k) not in (None, ""):
            return str(row[k]).strip()
    return None


def norm_utt(raw):
    out = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in raw)
    return out.strip("_") or "utt"


def probe(path):
    """(dur_s, sr, ch)，讀不到回 (None,None,None)。"""
    if Path(path).suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as w:
                fr = w.getframerate()
                return (w.getnframes() / fr if fr else None), fr, w.getnchannels()
        except Exception:
            pass
    if sf is not None:
        try:
            i = sf.info(str(path))
            return i.duration, i.samplerate, i.channels
        except Exception:
            pass
    return None, None, None


def probe_bytes(blob, suffix=".wav"):
    if sf is not None:
        try:
            i = sf.info(io.BytesIO(blob))
            return i.duration, i.samplerate, i.channels
        except Exception:
            pass
    if suffix == ".wav":
        try:
            with wave.open(io.BytesIO(blob), "rb") as w:
                fr = w.getframerate()
                return (w.getnframes() / fr if fr else None), fr, w.getnchannels()
        except Exception:
            pass
    return None, None, None


def read_meta(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if Path(path).suffix == ".jsonl":
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    first = text.split("\n", 1)[0]
    delim = "\t" if ("\t" in first or Path(path).suffix == ".tsv") else ","
    return [{(k or "").strip(): (None if v is None else str(v).strip())
             for k, v in r.items()} for r in csv.DictReader(io.StringIO(text), delimiter=delim)]


class Collector:
    def __init__(self):
        self.rows, self.rejects, self.seen = [], [], set()

    def add(self, utt, wav, text, spk, dur, sr, ch, split, src):
        if not text:
            self.reject(utt, "no_text", src); return
        if utt in self.seen:
            self.reject(utt, "dup_utt", src); return
        self.seen.add(utt)
        self.rows.append({"utt": utt, "wav": wav, "text": text, "spk": spk or "unknown",
                          "dur_s": "" if dur is None else round(float(dur), 3),
                          "sr": "" if sr is None else int(sr),
                          "ch": "" if ch is None else int(ch),
                          "split": split or "train", "src": src})

    def reject(self, utt, reason, src):
        self.rejects.append({"utt": utt, "reason": reason, "src": src})


def scan_cv(root, col):
    found = False
    for tsv in sorted(root.glob("*.tsv")):
        if tsv.stem not in ("validated", "dev", "test", "train", "invalidated", "other"):
            continue
        found = True
        split = "train" if tsv.stem == "validated" else tsv.stem
        for row in read_meta(tsv):
            rel = pick(row, PATH_KEYS)
            if not rel:
                continue
            wav = str((root / rel).resolve())
            if not os.path.exists(wav):
                col.reject(norm_utt(rel), "audio_missing", tsv.name); continue
            dur, sr, ch = probe(wav)
            col.add(norm_utt(Path(rel).stem), wav, pick(row, TEXT_KEYS),
                    pick(row, SPK_KEYS), dur, sr, ch, split, tsv.name)
    return found


def scan_parquet(root, col):
    files = sorted(root.rglob("*.parquet"))
    if not files:
        return False
    try:
        import pyarrow.parquet as pq
    except Exception:
        col.reject("(parquet)", "pyarrow_missing", "parquet"); return False
    for f in files:
        tbl = pq.read_table(f)
        cols = tbl.column_names
        tcol = next((c for c in TEXT_KEYS if c in cols), None)
        acol = next((c for c in PATH_KEYS if c in cols), None)
        if not tcol or not acol:
            col.reject(f.name, "no_text_or_audio_col", f.name); continue
        scols = [c for c in SPK_KEYS if c in cols]
        for i in range(tbl.num_rows):
            a = tbl[acol][i].as_py()
            blob = a.get("bytes") if isinstance(a, dict) else a
            if blob is None:
                col.reject(f"{f.name}:{i}", "audio_null", f.name); continue
            dur, sr, ch = probe_bytes(blob, ".wav")
            spk = pick({k: tbl[k][i].as_py() for k in scols}, SPK_KEYS)
            col.add(norm_utt(f"{f.stem}_{i:07d}"), f"{f.name}::{i}",
                    str(tbl[tcol][i].as_py() or "").strip(), spk, dur, sr, ch, None, f.name)
    return True


def scan_wds(root, col):
    tars = sorted(root.rglob("*.tar"))
    if not tars:
        return False
    for tar in tars:
        groups = defaultdict(dict)
        try:
            with tarfile.open(tar, "r:") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    base, ext = os.path.splitext(m.name)
                    ext = ext.lower()
                    fh = tf.extractfile(m)
                    if fh is None:
                        continue
                    if ext in AUDIO_EXT:
                        groups[base]["audio"] = fh.read()
                        groups[base]["ext"] = ext
                        groups[base]["member"] = m.name
                    elif ext in (".txt", ".json", ".text") or m.name.endswith(".normalized.txt"):
                        groups[base]["text"] = fh.read()
                    elif ext == ".asjson":
                        groups[base]["json"] = fh.read()
        except Exception as e:
            col.reject(tar.name, f"tar_error:{type(e).__name__}", "wds"); continue
        for base, g in groups.items():
            if "audio" not in g:
                continue
            text = None
            if "text" in g:
                text = g["text"].decode("utf-8", "replace").strip()
            elif "json" in g:
                try:
                    j = json.loads(g["json"].decode("utf-8", "replace"))
                    text = pick(j, TEXT_KEYS) if isinstance(j, dict) else None
                except Exception:
                    pass
            dur, sr, ch = probe_bytes(g["audio"], g.get("ext", ".wav"))
            col.add(norm_utt(Path(base).name), f"{tar}::{g.get('member', base)}", text,
                    None, dur, sr, ch, None, tar.name)
    return True


def scan_flat(root, meta_rows, col):
    if meta_rows:
        for i, row in enumerate(meta_rows):
            rel = pick(row, PATH_KEYS)
            if not rel:
                col.reject(f"row{i}", "no_path", "meta"); continue
            wav = str((root / rel).resolve())
            if not os.path.exists(wav):
                cand = list(root.rglob(Path(rel).name))
                if not cand:
                    col.reject(norm_utt(rel), "audio_missing", "meta"); continue
                wav = str(cand[0])
            d = pick(row, DUR_KEYS)
            try:
                dur = float(d) if d else None
            except (TypeError, ValueError):
                dur = None
            _, sr, ch = probe(wav)
            col.add(norm_utt(Path(wav).stem), wav, pick(row, TEXT_KEYS), pick(row, SPK_KEYS),
                    dur, sr, ch, pick(row, SPLIT_KEYS), "meta")
        return
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXT:
            continue
        text = None
        for cand in (p.with_suffix(".txt"), p.parent / (p.stem + ".normalized.txt")):
            if cand.exists():
                text = cand.read_text(encoding="utf-8", errors="replace").strip(); break
        # 沒有說話者欄位時，用相對於來源根目錄的第一層目錄名當說話者
        spk = None
        try:
            rel_parts = p.relative_to(root).parts
            if len(rel_parts) > 1:
                spk = rel_parts[0]
        except ValueError:
            pass
        dur, sr, ch = probe(str(p))
        col.add(norm_utt(p.stem), str(p), text, spk, dur, sr, ch, None, "flat")


def summarize(rows):
    durs = [float(r["dur_s"]) for r in rows if r["dur_s"] != ""]
    spk = Counter(r["spk"] for r in rows)
    spk_h = defaultdict(float)
    for r in rows:
        if r["dur_s"] != "":
            spk_h[r["spk"]] += float(r["dur_s"])
    top = sorted(spk_h.items(), key=lambda kv: -kv[1])[:15]
    b = Counter()
    for d in durs:
        b["<1s" if d < 1 else "1-3s" if d < 3 else "3-10s" if d < 10
          else "10-20s" if d < 20 else ">20s"] += 1
    tl = [len(r["text"]) for r in rows]
    return {
        "utterances": len(rows),
        "total_hours": round(sum(durs) / 3600, 3) if durs else None,
        "probed": len(durs), "unprobed": len(rows) - len(durs),
        "sample_rates": dict(Counter(r["sr"] for r in rows if r["sr"] != "")),
        "channels": dict(Counter(r["ch"] for r in rows if r["ch"] != "")),
        "splits": dict(Counter(r["split"] for r in rows)),
        "dur_buckets": dict(b),
        "speakers": len(spk),
        "speakers_top15_hours": {k: round(v / 3600, 3) for k, v in top},
        "speakers_with_lt_10_utts": sum(1 for v in spk.values() if v < 10),
        "text_chars_mean": round(sum(tl) / len(tl), 2) if tl else None,
        "text_le_3_chars_pct": round(100 * sum(1 for x in tl if x <= 3) / len(tl), 1) if tl else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.src).expanduser().resolve(), Path(a.out).expanduser().resolve()
    if not root.exists():
        sys.exit(f"來源不存在：{root}")
    out.mkdir(parents=True, exist_ok=True)

    col, how = Collector(), []
    if scan_cv(root, col):
        how.append("common-voice")
    if scan_parquet(root, col):
        how.append("parquet")
    if scan_wds(root, col):
        how.append("webdataset")
    if not col.rows:
        scan_flat(root, read_meta(a.meta) if a.meta else None, col)
        how.append("flat")
    if a.limit:
        col.rows = col.rows[: a.limit]

    cols = ["utt", "wav", "text", "spk", "dur_s", "sr", "ch", "split", "src"]
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(col.rows)
    with open(out / "reject.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["utt", "reason", "src"]); w.writeheader()
        w.writerows(col.rejects)
    rep = {"detected": how, "src": str(root), "summary": summarize(col.rows),
           "rejected": dict(Counter(r["reason"] for r in col.rejects))}
    (out / "audit.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if not col.rows:
        sys.exit("\n沒有認出任何資料 — 請用 --meta 給對照檔，或把佈局告知以新增 loader。")


if __name__ == "__main__":
    main()
