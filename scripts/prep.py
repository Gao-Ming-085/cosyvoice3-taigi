# SuíSiann -> CosyVoice3 訓練資料格式（含聲紋聚類分說話者）
import csv, os, re, math, onnxruntime, torch, torchaudio
CV = os.environ.get("CV_ROOT", os.path.expanduser("~/cv"))
ARC = os.environ.get("ARCHIVE", os.path.expanduser("~/cv-ckpt"))
import torchaudio.compliance.kaldi as kaldi
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

CSV = CV+"/ss/0.2.1/SuiSiann.csv"
WAV = CV+"/train/data/SuiSiann/wav"
OUT = CV+"/train/data/SuiSiann"
CAMP = CV+"/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/campplus.onnx"
INSTRUCT = "You are a helpful assistant. 请用闽南话表达。<|endofprompt|>"

rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
utt2wav, utt2text, dur = {}, {}, {}
skip = []
for r in rows:
    u = os.path.basename(r["音檔"]).replace(".wav", "")
    w = f"{WAV}/{u}.wav"
    t = (r["漢字"] or "").strip()
    if not os.path.exists(w): skip.append((u, "無音檔")); continue
    if len(re.findall(r"[\u4e00-\u9fff]", t)) < 2: skip.append((u, "文字過短")); continue
    try: d = float(r["長短"])
    except Exception: d = 0
    if d and d < 0.6: skip.append((u, f"太短{d}")); continue
    utt2wav[u] = w; utt2text[u] = t; dur[u] = d
print(f"可用 {len(utt2wav)} 支 / 總長 {sum(dur.values())/3600:.2f} 小時；剔除 {len(skip)} 支")
from collections import Counter
print("剔除原因:", dict(Counter(x[1][:6] for x in skip)))

opt = onnxruntime.SessionOptions(); opt.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
opt.intra_op_num_threads = 1
sess = onnxruntime.InferenceSession(CAMP, sess_options=opt, providers=["CPUExecutionProvider"])
def emb(u):
    a, sr = torchaudio.load(utt2wav[u])
    if sr != 16000: a = torchaudio.transforms.Resample(sr, 16000)(a)
    f = kaldi.fbank(a, num_mel_bins=80, dither=0, sample_frequency=16000)
    f = f - f.mean(dim=0, keepdim=True)
    return u, sess.run(None, {sess.get_inputs()[0].name: f.unsqueeze(0).numpy()})[0].flatten()

print("抽聲紋 embedding ...", flush=True)
E, order = {}, []
with ThreadPoolExecutor(max_workers=8) as ex:
    for fu in as_completed([ex.submit(emb, u) for u in utt2wav]):
        u, e = fu.result(); E[u] = e; order.append(u)
X = np.stack([E[u] for u in order]); X = X / np.linalg.norm(X, axis=1, keepdims=True)
S = X @ X.T
print(f"embedding 完成 {X.shape}；成對相似度 均值 {S[np.triu_indices(len(X),1)].mean():.3f}")

# 聚類：貪婪單連結，閾值掃描後挑穩定點
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
D = 1 - S; np.fill_diagonal(D, 0); D = np.clip((D + D.T) / 2, 0, None); np.savez(CV+"/ss_emb.npz", X=X, order=np.array(order))
Z = linkage(squareform(D, checks=False), method="average")
for th in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
    lab = fcluster(Z, t=th, criterion="distance")
    sizes = sorted(np.bincount(lab)[1:], reverse=True)
    print(f"  閾值 {th:.2f} -> {len(sizes)} 群, 大小 {sizes[:8]}")
