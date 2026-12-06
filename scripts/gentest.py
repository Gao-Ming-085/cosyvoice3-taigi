import sys, logging, torch, torchaudio
CV = os.environ.get("CV_ROOT", os.path.expanduser("~/cv"))
ARC = os.environ.get("ARCHIVE", os.path.expanduser("~/cv-ckpt"))
from pathlib import Path
sys.path.insert(0, CV+"/CosyVoice")
sys.path.insert(0, CV+"/CosyVoice/third_party/Matcha-TTS")
logging.getLogger("cosyvoice").setLevel(logging.ERROR)
from cosyvoice.cli.cosyvoice import CosyVoice3
E = Path(CV+"/E"); OUT = E / "gen"; OUT.mkdir(parents=True, exist_ok=True)
END = "<|endofprompt|>"
MIN = f"You are a helpful assistant. 请用闽南话表达。{END}"
CKP = CV+"/CosyVoice/examples/suisiann/cosyvoice3/exp/suisiann/llm/deepspeed/epoch_17_whole/mp_rank_00_model_states.pt"
S1 = "我佇厝里看電視，看到一半，無電矣，害我真驚。"
JOBS = [("g1_tsa", "昨昏" + S1, "A"),
        ("g2_koma", "昨昏暗時，" + S1, "A"),
        ("g3_kiansi", "暗時我佇厝里看電視，看到一半，無電矣，害我驚死。", "A"),
        ("g4_story", "昨昏我去市場買魚。市場內人真濟，我行甲真久才買著一條好魚。轉來的時陣，日頭已經落去矣。我佇厝里看電視，看到一半，無電矣，害我真驚。我母在門口等吾，見著我，伊真歡喜。", "A"),
        ("g5_story_refB", "昨昏我去市場買魚。市場內人真濟，我行甲真久才買著一條好魚。轉來的時陣，日頭已經落去矣。我佇厝里看電視，看到一半，無電矣，害我真驚。我母在門口等吾，見著我，伊真歡喜。", "B")]
cv = CosyVoice3(CV+"/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B", fp16=True)
sd = {k: v.to(torch.float16) for k, v in torch.load(CKP, map_location="cpu")["module"].items()}
print("套用 epoch17:", cv.model.llm.load_state_dict(sd, strict=False), flush=True)
for tag, txt, ref in JOBS:
    try:
        wav = torch.cat([c["tts_speech"] for c in cv.inference_instruct2(txt, MIN, str(E / ("ref_" + ref + ".wav")))], dim=1)
        torchaudio.save(str(OUT / (tag + ".wav")), wav, cv.sample_rate)
        d = wav.shape[1] / cv.sample_rate
        syl = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
        print(f"[{tag}] {d:.2f}s {d/max(1,syl):.3f} :: {txt}", flush=True)
    except Exception as e:
        print(f"[{tag}] 失敗 {type(e).__name__}: {str(e)[:100]}", flush=True)
print("完成", flush=True)
