#!/usr/bin/env python3
"""build_model.py — 生の文章から、内容語の辞書と文脈の判定を数える（正解なし）。

  export SEDTOK_CORPUS="a.txt b.txt c.txt"                      # 本体と同じ指定（青空文庫形式）。corpus.py が読む
  python build_model.py --tables data --out MODEL_DIR
  python build_model.py --tables data --raw RAW.txt --out MODEL_DIR   # または、ふつうの文章のファイルを渡す

  units.tsv   : 内容のかたまり / それだけで 1 つのかたまりとして出た回数
  context.tsv : 字 / 「を」の前に来る度合い / 「を」の後に来る度合い
  params.json : 設定

文章を半分ずつに分け、片方で数えた回数でもう片方を切る（自分自身の 1 回を証拠にしないため）。
切り直した結果から数え直す、を rounds 回くり返す。文章のどこが機能語かは、教えない。
"""
import argparse, json, math, os, re, sys
from collections import Counter
import numpy as np
from rate_tokenizer import RateTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--tables", required=True); ap.add_argument("--raw", nargs="+", help="省くと corpus.py（SEDTOK_CORPUS / corpus.txt）から読む"); ap.add_argument("--out", required=True)
ap.add_argument("--encoding", default="utf-8"); ap.add_argument("--chars", type=int, default=1500000, help="RAW 1 つごとに、先頭から使う字数")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--gF", type=float, default=2.0, help="機能語の読み方への加点"); ap.add_argument("--wj", type=float, default=0.5, help="文脈の判定の重み")
ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--rho", type=float, default=0.03, help="見たことのないかたまりの、1 字ごとの出にくさ")
ap.add_argument("--hd_scale", type=float, default=5.0, help="ひらがなの表の回数に掛ける倍率")
ap.add_argument("--min_unit", type=float, default=2, help="units.tsv に残す最小の回数")
a = ap.parse_args()

if a.raw: raw = "\n".join(open(p, encoding=a.encoding, errors="ignore").read()[:a.chars] for p in a.raw)
else:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import corpus; raw = corpus.load()
pieces = [x for x in re.split(r"(?<=。)|\n", raw) if 4 <= len(x) <= 200]
alltext = "\n".join(pieces); uni = Counter(alltext); bi = Counter(zip(alltext, alltext[1:]))
EN = {ch: math.log((bi[(ch, "を")] + 0.5) / (uni[ch] + 50)) for ch in uni if ch not in "\n\t"}; SB = {ch: math.log((bi[("を", ch)] + 0.5) / (uni[ch] + 50)) for ch in EN}
ev, sv = np.array(list(EN.values())), np.array(list(SB.values())); stats = [float(ev.mean()), float(ev.std()), float(sv.mean()), float(sv.std()), float((sv.max() - sv.mean()) / sv.std())]
params = {"stats": stats, "alpha": a.alpha, "rho": a.rho, "gF": a.gF, "wj": a.wj, "hd_scale": a.hd_scale}
tk = RateTokenizer(a.tables, dict(params, EN=EN, SB=SB)); HD = tk.HD

def with_hd(u):
    z = Counter(u)
    for w, k in HD.items(): z[w] += a.hd_scale * k
    return z
def count(texts, u, whole_stretch):
    """u で texts を切り、内容のかたまりを数える。whole_stretch: 機能語と記号にはさまれた区間を丸ごと 1 つと数える"""
    NC = sum(u.values()); out = Counter()
    for T in texts:
        s0 = None
        for s, e, k in tk.decode(T, u, NC) + [(len(T), len(T), "P")]:
            if k == "C":
                if whole_stretch: s0 = s if s0 is None else s0; e0 = e
                else: out[T[s:e]] += 1
            elif s0 is not None: out[T[s0:e0]] += 1; s0 = None
    return out
A, B = pieces[0::2], pieces[1::2]; print(f"機能語 {len(tk.FD)} / ひらがなの内容語 {len(HD)} / 数える文章 {len(pieces)} 片 {len(alltext)} 字", flush=True)
uA, uB = count(A, with_hd({}), True), count(B, with_hd({}), True)                 # 0 巡目: 表 2 つだけで切り、はさまれた区間を数える
for r in range(a.rounds - 1):
    uA, uB = count(A, with_hd(uB), False), count(B, with_hd(uA), False)           # 片方で数えた回数で、もう片方を切り直す
    print(f"{r + 1} 巡目: 内容のかたまり {len(uA + uB)} 種", flush=True)
units = uA + uB; os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "units.tsv"), "w", encoding="utf-8") as f:
    f.write("# form<TAB>count (content stretches counted from raw text only; the hiragana table is added when the model is loaded)\n")
    for w, k in sorted(units.items(), key=lambda t: (-t[1], t[0])):
        if k >= a.min_unit and "\t" not in w and not w.startswith("#"): f.write(f"{w}\t{k:g}\n")
with open(os.path.join(a.out, "context.tsv"), "w", encoding="utf-8") as f:
    f.write("# character<TAB>log rate before wo<TAB>log rate after wo\n")
    for ch in sorted(EN):
        if ch != "#": f.write(f"{ch}\t{EN[ch]:.4f}\t{SB[ch]:.4f}\n")
json.dump(params, open(os.path.join(a.out, "params.json"), "w", encoding="utf-8"), indent=1); print("saved", a.out)
