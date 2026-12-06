#!/usr/bin/env python3
"""文字正規化 + 品質過濾。吃 01 的 manifest.csv，吐 manifest.clean.csv。

為什麼要正規化：台語書寫不統一（本字／借字／漢羅並列），基底 tokenizer 是
Qwen2 BPE，少見異體字會被切成多個 subword → 發音不穩。這一層把寫法收斂。

規則（可依 audit.json 調整）：
  1. NFKC；全形標點轉半形再映射到白名單
  2. 拆括號內的台羅/POJ：「無講了（bô-kóng-liáu）」→「無講了」
     （只拆含拉丁字母或底線的括號；純中文括號保留）
  3. 可選 configs/variant-map.tsv：異體字 → 常用字（一行一組，TAB 分隔）
  4. 標點白名單 。 ， 、 ； ： ！ ？ ％ 其他標點一律拿掉
  5. 過濾：时长 [0.8, 20.0]s、字數 [1, 60]、拉丁字母占比 < 30%

用法：
  python scripts/02_clean.py --in data/processed/manifest.csv --out data/processed \
      [--min-dur 0.8] [--max-dur 20] [--max-chars 60] [--variant-map configs/variant-map.tsv]
"""
from __future__ import annotations
import argparse, csv, json, re, sys, unicodedata
from collections import Counter
from pathlib import Path

PUNCT_MAP = {
    ",": "，", ";": "；", ":": "：", "?": "？", "!": "！",
    "，": "，", "、": "、", "。": "。", "．": "。", "・": "。",
    "；": "；", "：": "：", "？": "？", "！": "！",
    "～": "", "~": "", "…": "", "・": "",
    "「": "", "」": "", "『": "", "』": "", "“": "", "”": "",
    "‘": "", "’": "", "（": "", "）": "", "(": "", ")": "",
    "【": "", "】": "", "《": "", "》": "", "〈": "", "〉": "",
    "·": "", "‧": "", "＊": "", "*": "", "#": "", "@": "", "&": "",
    "＂": "", '"': "", "'": "", "‘": "", "＇": "", "/": "", "\\": "",
    "|": "", "＿": "", "_": "", "+": "", "=": "", "<": "", ">": "",
    "[": "", "]": "", "{": "", "}": "", "$": "", "^": "", "%": "",
}
KEEP_PUNCT = set("，、；：！？。")
LATIN_RE = re.compile(r"[A-Za-zÀ-ÿĀ-ſƀ-ɏ]")
# 括號內含拉丁字母或底線 → 判定為台羅/POJ 註解，整組拆掉
ROMAJI_PAREN_RE = re.compile(
    r"[（(][^（()）]*(?:[A-Za-zÀ-ÿ_0-9\u0300-\u036f])[^（()）]*[）)]")
WS_RE = re.compile(r"\s+")


def load_variant_map(path):
    m = {}
    if not path:
        return m
    p = Path(path)
    if not p.exists():
        print(f"警告：variant-map 不存在，略過：{p}", file=sys.stderr)
        return m
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0]:
            m[parts[0]] = parts[1]
    return m


def strip_romaji_parens(t):
    prev = None
    while prev != t:
        prev = t
        t = ROMAJI_PAREN_RE.sub("", t)
    return t


def normalize(text, vmap):
    """回傳 (正規化後文字, 被丟掉的拉丁字母數)。

    丟掉拉丁字母是必要的（tokenizer 讀不了台羅變調符），但「伊講伊beh來 → 伊講伊來」
    這種靜默吃字會改變語意，所以要把數量帶出來讓人查得見。
    """
    t = unicodedata.normalize("NFKC", text)
    t = strip_romaji_parens(t)
    for k, v in vmap.items():
        t = t.replace(k, v)
    dropped_latin = len(LATIN_RE.findall(t))   # 要在下面的丟字母迴圈之前數
    out = []
    for ch in t:
        if ch.isspace():
            out.append(" ")
        elif "一" <= ch <= "鿿" or "豈" <= ch <= "﫿":
            out.append(ch)                      # CJK（含擴展 A）
        elif ch in PUNCT_MAP:
            r = PUNCT_MAP[ch]
            if r:
                out.append(r)
        elif ch.isdigit():
            out.append(ch)                      # 數字留給 tokenizer；必要時可加讀音展開
        elif LATIN_RE.match(ch):
            continue                            # 殘留拉丁字母直接丟
        # 其他（emoji、罕用符號）丟掉
    t = "".join(out)
    t = WS_RE.sub("", t)
    # 標點不可開頭、不可連續
    t = t.lstrip("，、；：！？。")
    t = re.sub(r"([，、；：！？。]){2,}", r"\1", t)
    t = t.rstrip("，、；：")          # 句尾停頓號砍掉，但 。！？ 是語調線索，留著
    return t, dropped_latin


def reject_reason(row, text, args):
    if not text:
        return "empty_after_norm"
    if len(text) > args.max_chars:
        return "too_long"
    if len(text) < args.min_chars:
        return "too_short"
    latin = len(LATIN_RE.findall(text))
    if latin / max(len(text), 1) > args.max_latin_ratio:
        return "latin_heavy"
    if row["dur_s"] != "":
        d = float(row["dur_s"])
        if d < args.min_dur:
            return "dur_short"
        if d > args.max_dur:
            return "dur_long"
    if row["sr"] != "" and int(row["sr"]) < args.min_sr:
        return "sr_too_low"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-dur", type=float, default=0.8)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--min-chars", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=60)
    ap.add_argument("--max-latin-ratio", type=float, default=0.3)
    ap.add_argument("--min-sr", type=int, default=16000)
    ap.add_argument("--variant-map", default=None)
    ap.add_argument("--dry-run-changes", type=int, default=20,
                    help="印幾筆「改動前→後」給你人工核對（0 = 不印）")
    a = ap.parse_args()

    src = Path(a.inp); out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    vmap = load_variant_map(a.variant_map)

    keep, drop = [], []
    changed, reasons = [], Counter()
    with open(src, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw = row["text"]
            txt, nlatin = normalize(raw, vmap)
            r = reject_reason(row, txt, a)
            if r:
                reasons[r] += 1
                drop.append({**row, "text_norm": txt, "reason": r})
                continue
            if txt != raw.strip():
                changed.append((raw, txt))
            keep.append({**row, "text": txt, "latin_dropped": nlatin})

    cols = ["utt", "wav", "text", "spk", "dur_s", "sr", "ch", "split", "src", "latin_dropped"]
    with open(out / "manifest.clean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(keep)
    with open(out / "manifest.rejected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["text_norm", "reason"], extrasaction="ignore")
        w.writeheader(); w.writerows(drop)

    durs = [float(r["dur_s"]) for r in keep if r["dur_s"] != ""]
    tl = [len(r["text"]) for r in keep]
    rep = {"input": len(keep) + len(drop), "kept": len(keep), "dropped": len(drop),
           "drop_reasons": dict(reasons),
           "kept_hours": round(sum(durs) / 3600, 3) if durs else None,
           "kept_speakers": len({r["spk"] for r in keep}),
           "text_changed": len(changed),
           "text_chars_mean": round(sum(tl) / len(tl), 2) if tl else None,
           "text_le_3_chars_pct": round(100 * sum(1 for x in tl if x <= 3) / len(tl), 1) if tl else None,
           "variant_map_entries": len(vmap),
           "lines_with_dropped_latin": sum(1 for r in keep if int(r.get("latin_dropped") or 0) > 0),
           "note": "lines_with_dropped_latin > 0 代表有漢羅混寫的行被吃掉字母，"
                   "請到 manifest.clean.csv 依 latin_dropped 欄篩掉，或補 variant-map"}
    (out / "clean_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))

    if a.dry_run_changes:
        print("\n--- 改動範例（人工核對用，確認規則沒誤傷）---")
        for raw, txt in changed[: a.dry_run_changes]:
            print(f"  {raw!r}\n    → {txt!r}")


if __name__ == "__main__":
    main()
