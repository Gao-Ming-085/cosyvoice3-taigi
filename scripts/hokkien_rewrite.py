import sys
CV = os.environ.get("CV_ROOT", os.path.expanduser("~/cv"))
ARC = os.environ.get("ARCHIVE", os.path.expanduser("~/cv-ckpt"))
TX = CV+"/CosyVoice/examples/suisiann/cosyvoice3/data/train/text"
corpus = "".join(l.split(" ", 1)[1] for l in open(TX) if " " in l)
TABLE = [("昨天","昨昏"),("今天","今仔日"),("明天","明仔載"),("晚上","暗時"),("中午","中晝"),("剛才","拄才"),
         ("現在","這馬"),("這裡","遮"),("那裡","遐"),("裡面","內面"),("外面","外口"),("下面","下跤"),
         ("後面","後壁"),("很多","真濟"),("多少","偌濟"),("非常","真"),("比較","較"),("沒有","無"),
         ("可以","會當"),("知道","知影"),("喜歡","歡喜"),("什麼","啥物"),("我們","咱"),("你們","恁"),
         ("他們","in"),("為什麼","按怎"),("怎麼","按怎"),("這樣","按呢"),("不是","毋是"),("不用","免"),
         ("沒關係","無代誌"),("謝謝","多謝"),("吃飯","食飯"),("睡覺","睏"),("走路","行路"),("害怕","驚"),
         ("嚇到","驚"),("嚇一跳","驚"),("停電","無電"),("東西","代誌"),("事情","代誌"),("可愛","古錐"),
         ("一直","直直"),("孩子","囝"),("馬上","趕緊"),("很","真"),("不","毋"),("吃","食"),("跑","走")]
TABLE = TABLE + [("里面","內面"),("什么","啥物"),("我们","咱"),("怎么","按怎"),("这样","按呢"),("睡觉","睏"),("谢谢","多謝"),("停电","無電"),("吃饭","食飯"),("东西","代誌"),("很","真"),("吓","驚")]
FORCE = [("嚇","驚"),("真多","真濟"),("昨昏暗時","昨昏"),("突然","煞")]
TABLE = TABLE + FORCE
TABLE = sorted(set(TABLE), key=lambda p: -len(p[0]))
def cnt(w): return corpus.count(w)
def rewrite(t):
    hits, skip = [], []
    for m, h in TABLE:
        if m not in t: continue
        if cnt(m) == 0 or cnt(m) * 10 < cnt(h) or m in [x[0] for x in FORCE]:
            n = t.count(m); t = t.replace(m, h); hits.append((m, h, n))
        else:
            skip.append((m, h, cnt(m)))
    return t, hits, skip
if len(sys.argv) > 1 and sys.argv[1] == "--table":
    for m, h in sorted(TABLE, key=lambda p: p[0]):
        mark = "會替換" if (cnt(m) == 0 or cnt(m) * 10 < cnt(h) or m in [x[0] for x in FORCE]) else "保留（語料本身也用 " + str(cnt(m)) + " 次）"
        print(f"{m} → {h}   目標詞語料 {cnt(h)} 次   {mark}")
    sys.exit()
t = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
out, hits, skip = rewrite(t)
print("改寫後:", out)
for m, h, n in hits:
    flag = "" if cnt(h) else "  ← 注意：目標詞也不在語料裡"
    print(f"  改 {m} → {h} ×{n}（語料 {cnt(h)} 次）{flag}")
for m, h, c in skip:
    print(f"  留 {m}（語料自己也用 {c} 次，不換）")
unk = sorted({c for c in out if "\u4e00" <= c <= "\u9fff" and corpus.count(c) == 0})
print("  ⚠ 語料中從沒出現過的字（高風險破音）:" + " ".join(unk) if unk else "  ✓ 每個字都在語料裡出現過")
