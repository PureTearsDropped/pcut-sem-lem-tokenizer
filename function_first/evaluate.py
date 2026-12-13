#!/usr/bin/env python3
"""evaluate.py — 切れ目を、品詞つきの文章と比べる。

  python evaluate.py --tables data --model MODEL_DIR --treebank TEST.conllu [TEST2.conllu …]
  python evaluate.py --rules rules.tsv --tables data --model MODEL_DIR --treebank TEST.conllu    # rule_tokenizer で

三つの数を出す。正解も同じ規則でまとめてから比べる。
  トークン       : 内容語と、（つなげた）機能語だけで切る
  単位           : 述語（内容 + 述語に付く機能語）は 1 つ、名詞に付く機能語の連なりは 1 つ
  文節の始まり   : 文節の印（BunsetuBILabel）と比べる
"""
import argparse
from rate_tokenizer import RateTokenizer, is_hiragana
import treebank as tb
ap = argparse.ArgumentParser(); ap.add_argument("--tables", required=True); ap.add_argument("--model", required=True); ap.add_argument("--treebank", required=True, nargs="+")
ap.add_argument("--rules", help="rules.tsv を渡すと rule_tokenizer で切る"); ap.add_argument("--show", type=int, default=5)
a = ap.parse_args(); data = [s for p in a.treebank for s in tb.read(p)]
if a.rules:
    from rule_tokenizer import RuleTokenizer
    tk = RuleTokenizer(a.model, a.tables, a.rules)
else: tk = RateTokenizer(a.tables, a.model)

def starts(text, dec, predicate):
    if a.rules: return tk.unit_starts(text, dec, predicate)
    p = set(); pf = False
    for s, e, k in dec:
        w = text[s:e]; f = k == "F"
        if not (f and (pf or (predicate and tk.kind(w, text[s - 1] if s else "") == "V"))): p.add(s)
        pf = f
    return p - {0}
c = {"tok": [0, 0, 0], "unit": [0, 0, 0], "ph": [0, 0, 0]}
def add(key, g, p): c[key][0] += len(g & p); c[key][1] += len(p - g); c[key][2] += len(g - p)
for text, toks, gstarts in data:
    gt = set(); gu = set(); pf = False
    for s, e, x in toks:
        f = tb.is_func(x)
        if not (f and pf): gt.add(s)
        if not (f and (pf or tb.is_verb_type(x))): gu.add(s)
        pf = f
    dec = tk.decode(text)
    add("tok", gt - {0}, starts(text, dec, False)); add("unit", gu - {0}, starts(text, dec, True))
    ps = set(); prevk = "P"; prevw = ""
    for s, e, k in dec:
        if k == "C" and (prevk != "C" or is_hiragana(prevw[-1])): ps.add(s)      # 文節: 内容で始まる。ひらがなで終わる内容語の次は、新しい文節
        if k == "C": prevw = text[s:e]
        prevk = k
    add("ph", set(gstarts) - {0}, ps - {0})
print(f"文 {len(data)}")
for key, name in (("tok", "トークン      "), ("unit", "単位の切れ目  "), ("ph", "文節の始まり  ")):
    tp, fp, fn = c[key]; print(f"{name} F1 {2*tp/(2*tp+fp+fn):.3f}（適合率 {tp/(tp+fp):.3f} 再現率 {tp/(tp+fn):.3f}）")
for text, _, _ in data[:a.show]: print("  " + tk.show(text))
