#!/usr/bin/env bash
# 不用真實資料就能驗證整條管線：合成三種佈局的假音訊，跑 01→02→03 並檢查輸出。
# 放資料前、或改完腳本後，先跑這個。
#
#   bash scripts/00_selftest.sh [工作目錄]
#
# 檢查點（都是踩過或推過才會寫的）：
#   * 三種佈局都認得出來：flat / common-voice tsv / webdataset tar
#   * 混採樣率（16k/22k/32k/44k/48k）與立體聲 → 全部變成 24000 / 1ch / PCM_16
#   * utt.split('_')[0] == utt2spk 的 spk（官方 prepare_data.py 的約定）
#   * spk2utt 與 utt2spk 互相一致
#   * wav.scp 指向的檔案真的存在
#   * 台羅括號被拆掉、句尾 。！？ 保留
#   * 說話者太少時不會把 train 切空
set -euo pipefail
W=${1:-/tmp/cv3_selftest}
HERE=$(cd "$(dirname "$0")/.." && pwd)
rm -rf "$W"; mkdir -p "$W"
python3 - "$W" <<'PY'
import numpy as np, soundfile as sf, os, csv, tarfile, io, random, sys
W=sys.argv[1]; random.seed(1)
TEXTS=["無講了（bô-kóng-liáu）","今仔日天氣真好，欲出去行行無？","媠（súi）",
       "伊講伊beh來，但是伊無來，因為伊有代誌","「引用」測試，《書名》","無",
       "Hello 混英文 in the middle","這个物件是咱台語叫作媠，彼个是好看的意思，咱攏知影","「"]
def tone(f,d,sr,ch=1):
    t=np.arange(int(d*sr))/sr
    x=(0.3*np.sin(2*np.pi*(200+f)*t)).astype('float32')
    return np.stack([x]*ch,1)
for spk,sr in {"spkA":16000,"spkB":44100,"spkC":22050}.items():
    d=f"{W}/raw/flat/{spk}"; os.makedirs(d,exist_ok=True)
    for i,txt in enumerate(TEXTS):
        ch=2 if (spk=="spkB" and i%3==0) else 1
        sf.write(f"{d}/{spk}_{i:03d}.wav",tone(i,random.uniform(.4,3),sr,ch),sr,subtype="PCM_16")
        open(f"{d}/{spk}_{i:03d}.txt","w",encoding="utf-8").write(txt)
os.makedirs(f"{W}/raw/cv/clips",exist_ok=True); rows=[]
for i,txt in enumerate(TEXTS*4):
    spk=random.choice(["c1","c1","c1","c2","c3"])
    sf.write(f"{W}/raw/cv/clips/clip{i:04d}.wav",tone(i,random.uniform(.5,2),32000),32000,subtype="PCM_16")
    rows.append({"client_id":spk,"path":f"clips/clip{i:04d}.wav","text":txt})
with open(f"{W}/raw/cv/validated.tsv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t"); w.writeheader(); w.writerows(rows)
os.makedirs(f"{W}/raw/wds",exist_ok=True)
with tarfile.open(f"{W}/raw/wds/train-000000.tar","w") as tf:
    for i,txt in enumerate(TEXTS[:6]):
        buf=io.BytesIO(); sf.write(buf,tone(i,1.2,48000),48000,format="WAV",subtype="PCM_16"); b=buf.getvalue()
        for nm,data in ((f"utt{i:03d}.wav",b),(f"utt{i:03d}.txt",txt.encode())):
            ti=tarfile.TarInfo(nm); ti.size=len(data); tf.addfile(ti,io.BytesIO(data))
print("合成資料就緒")
PY
for L in flat cv wds; do
  echo "=== $L ==="
  python3 "$HERE/scripts/01_audit.py" --src "$W/raw/$L" --out "$W/p_$L" >/dev/null
  python3 "$HERE/scripts/02_clean.py" --in "$W/p_$L/manifest.csv" --out "$W/p_$L" --dry-run-changes 0 >/dev/null
  python3 "$HERE/scripts/03_kaldi.py" --in "$W/p_$L/manifest.clean.csv" --out "$W/k_$L" --workers 2 >/dev/null
done
python3 - "$W" <<'PY'
import sys, json, os, glob, collections, soundfile as sf
W=sys.argv[1]; fail=[]
for L in ("flat","cv","wds"):
    k=f"{W}/k_{L}"
    rep=json.load(open(f"{k}/kaldi_report.json"))
    if rep["failed"]: fail.append(f"{L}: {rep['failed']} 筆轉檔失敗")
    if sum(rep["splits"].values())==0: fail.append(f"{L}: 切分後是空的")
    if rep["splits"].get("train",0)==0: fail.append(f"{L}: train 是空的（切分邏輯壞了）")
    c=collections.Counter()
    for f in glob.glob(f"{k}/wav24/*/*.wav"):
        i=sf.info(f); c[(int(i.samplerate),i.channels,i.subtype)]+=1
    if set(c)!={(24000,1,"PCM_16")}: fail.append(f"{L}: 音訊規格不統一 {dict(c)}")
    for split in ("train","dev","test"):
        p=f"{k}/{split}/utt2spk"
        if not os.path.exists(p): continue
        u2s=dict(l.rstrip("\n").split(" ",1) for l in open(p,encoding="utf-8"))
        for u,s in u2s.items():
            if u.split("_")[0]!=s: fail.append(f"{L}/{split}: utt 前綴不等於 spk → {u}/{s}")
        for l in open(f"{k}/{split}/spk2utt",encoding="utf-8"):
            spk,uts=l.rstrip("\n").split(" ",1)
            for u in uts.split():
                if u2s.get(u)!=spk: fail.append(f"{L}/{split}: spk2utt 與 utt2spk 不一致 {u}")
        for l in open(f"{k}/{split}/wav.scp",encoding="utf-8"):
            _,v=l.rstrip("\n").split(" ",1)
            if not os.path.exists(v): fail.append(f"{L}/{split}: wav.scp 指向不存在的檔案 {v}")
        ins=set(l.split(" ",1)[1].strip() for l in open(f"{k}/{split}/instruct",encoding="utf-8"))
        if ins and not all("闽南话" in x for x in ins): fail.append(f"{L}/{split}: instruct 不是閩南話那句")
txts=[l.split(" ",1)[1].strip() for l in open(f"{W}/k_cv/train/text",encoding="utf-8") if " " in l]
if any("ｂ" in t or "bô" in t or "（" in t or "(" in t for t in txts): fail.append("台羅括號沒拆乾淨")
for f in glob.glob(f"{W}/k_cv/*/text"):
    for l in open(f,encoding="utf-8"):
        if " " in l: txts.append(l.split(" ",1)[1].strip())
if not any(t.endswith(("。","？","！")) for t in txts): fail.append("句尾語調標點被誤砍")
if any("beh" in t for t in txts): fail.append("拉丁字母沒丟")
print("\n" + ("✗ 失敗：\n  " + "\n  ".join(fail) if fail else "✓ 全部檢查通過"))
sys.exit(1 if fail else 0)
PY
