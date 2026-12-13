#!/usr/bin/env python3
"""evaluate.py — 単位の切れ目と、文節の始まりを、品詞つきの文章と比べる。

  python evaluate.py --tables data --model MODEL_DIR --treebank TEST.conllu [TEST2.conllu …]

単位: 述語（内容 + 述語に付く機能語）は 1 つ、名詞に付く機能語の連なりは 1 つ。正解も同じ規則でまとめてから比べる。
"""
import argparse
from rate_tokenizer import RateTokenizer, is_hiragana
import treebank as tb
ap = argparse.ArgumentParser(); ap.add_argument("--tables", required=True); ap.add_argument("--model", required=True); ap.add_argument("--treebank", required=True, nargs="+"); ap.add_argument("--show", type=int, default=5)
a = ap.parse_args(); tk = RateTokenizer(a.tables, a.model); data = [s for p in a.treebank for s in tb.read(p)]
tp = fp = fn = stp = sfp = sfn = 0
for text, toks, gstarts in data:
    g = set(); pf = False
    for s, e, x in toks:
        f = tb.is_func(x)
        if not (f and (pf or tb.is_verb_type(x))): g.add(s)
        pf = f
    dec = tk.decode(text); p = set(); pf = False; ps = set(); prevk = "P"; prevw = ""
    for s, e, k in dec:
        w = text[s:e]; f = k == "F"
        if not (f and (pf or tk.kind(w, text[s - 1] if s else "") == "V")): p.add(s)
        if k == "C" and (prevk != "C" or is_hiragana(prevw[-1])): ps.add(s)      # 文節: 内容で始まる。ひらがなで終わる内容語の次は、新しい文節
        if k == "C": prevw = w
        pf = f; prevk = k
    g.discard(0); p.discard(0); tp += len(g & p); fp += len(p - g); fn += len(g - p)
    gs = set(gstarts) - {0}; ps.discard(0); stp += len(gs & ps); sfp += len(ps - gs); sfn += len(gs - ps)
print(f"文 {len(data)}")
print(f"単位の切れ目   F1 {2*tp/(2*tp+fp+fn):.3f}（適合率 {tp/(tp+fp):.3f} 再現率 {tp/(tp+fn):.3f}）")
print(f"文節の始まり   F1 {2*stp/(2*stp+sfp+sfn):.3f}（適合率 {stp/(stp+sfp):.3f} 再現率 {stp/(stp+sfn):.3f}）")
for text, _, _ in data[:a.show]: print("  " + tk.show(text))
