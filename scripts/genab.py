import sys, logging, torch, torchaudio
CV = os.environ.get("CV_ROOT", os.path.expanduser("~/cv"))
ARC = os.environ.get("ARCHIVE", os.path.expanduser("~/cv-ckpt"))
from pathlib import Path
sys.path.insert(0, CV+"/CosyVoice")
sys.path.insert(0, CV+"/CosyVoice/third_party/Matcha-TTS")
logging.getLogger("cosyvoice").setLevel(logging.ERROR)
from cosyvoice.cli.cosyvoice import CosyVoice3
E = Path(CV+"/E"); OUT = E / "gen" / "ab"; OUT.mkdir(parents=True, exist_ok=True)
END = "<|endofprompt|>"
MIN = f"You are a helpful assistant. 请用闽南话表达。{END}"
CKP = CV+"/CosyVoice/examples/suisiann/cosyvoice3/exp/suisiann/llm/deepspeed/epoch_17_whole/mp_rank_00_model_states.pt"
TXT = [("01", "昨昏我去市場買一條好魚。"),
       ("02", "我佇厝里看電視，看到一半煞無電。"),
       ("03", "明仔載欲去外口食飯，汝知影否？"),
       ("04", "我母在門口等吾，見著我，伊真歡喜。")]
cv = CosyVoice3(CV+"/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B", fp16=True)
def run(tag):
    for n, txt in TXT:
        wav = torch.cat([c["tts_speech"] for c in cv.inference_instruct2(txt, MIN, str(E / "ref_A.wav"))], dim=1)
        torchaudio.save(str(OUT / (n + "_" + tag + ".wav")), wav, cv.sample_rate)
        d = wav.shape[1] / cv.sample_rate
        print(f"[{n}_{tag}] {d:.2f}s :: {txt}", flush=True)
print("=== 訓練前（base，未微調） ===", flush=True)
run("before")
sd = {k: v.to(torch.float16) for k, v in torch.load(CKP, map_location="cpu")["module"].items()}
print("載入 epoch17:", cv.model.llm.load_state_dict(sd, strict=False), flush=True)
print("=== 訓練後（epoch 17） ===", flush=True)
run("after")
print("完成", flush=True)
