#!/usr/bin/env python3
"""build_tables.py — 品詞つきの文章から、借りる表（TSV 3 つ）を作る。

  python build_tables.py --out data --source "出どころの説明"                          # SEDTOK_CORPUS のコーパスを fugashi で解析
  python build_tables.py --treebank TRAIN.conllu --out data --source "出どころの説明"   # 品詞つきの文章から

  function_words.tsv : つなげた機能語（助詞・助動詞の連なり）  形 / 回数 / 中の切れ目
  function_parts.tsv : 機能語の部品                              形 / 型（N: 名詞に付く, V: 述語に付く）
  hiragana_words.tsv : ひらがなだけで書く、機能語でない語        形 / 回数

同梱の data/ は、青空文庫の作品を fugashi で解析して数えたもの。
品詞つきの文章（--treebank）から作った表を配るときは、その文章のライセンスに従うこと。
"""
import argparse, os, sys
from collections import Counter, defaultdict
from rate_tokenizer import is_hiragana
import treebank as tb
ap = argparse.ArgumentParser(); ap.add_argument("--treebank", help="省くと、corpus.py のコーパスを fugashi (UniDic) で解析して数える"); ap.add_argument("--out", required=True); ap.add_argument("--source", required=True)
ap.add_argument("--min_function", type=int, default=2); ap.add_argument("--min_hiragana", type=int, default=3); ap.add_argument("--min_context", type=int, default=3)
a = ap.parse_args(); FD = Counter(); FSEG = defaultdict(Counter); cls = defaultdict(Counter); byc = defaultdict(Counter); HD = Counter()
def tagged_corpus():
    """本体と同じコーパス（SEDTOK_CORPUS / corpus.txt）を fugashi で解析する -> (文, [(start, end, 品詞)])"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import corpus, fugashi
    tg = fugashi.Tagger()
    for line in corpus.load().split("\n"):
        toks = []; p = 0
        for w in tg(line):
            s = line.find(w.surface, p)
            if s < 0: continue
            p = s + len(w.surface); toks.append((s, p, f"{w.feature.pos1}-{w.feature.pos2}"))
        yield line, toks, None
for text, toks, _ in (tb.read(a.treebank) if a.treebank else tagged_corpus()):
    run = []
    for s, e, x in toks + [(0, 0, "END")]:
        f = tb.is_func(x)
        if f:
            t = "V" if tb.is_verb_type(x) else "N"; cls[(text[s:e], s > 0 and is_hiragana(text[s - 1]))][t] += 1
            if s > 0: byc[(text[s:e], text[s - 1])][t] += 1
        elif x != "END" and all(is_hiragana(c) for c in text[s:e]): HD[text[s:e]] += 1
        if f and (not run or run[-1][1] == s): run.append((s, e))
        else:
            if run: w = text[run[0][0]:run[-1][1]]; FD[w] += 1; FSEG[w][tuple(q - run[0][0] for _, q in run)] += 1
            run = [(s, e)] if f else []
os.makedirs(a.out, exist_ok=True)
def write(name, head, rows):
    with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
        f.write(f"# {head}\n# source: {a.source}\n")
        for r in rows: f.write("\t".join(map(str, r)) + "\n")
    print(name, len(rows))
fd = sorted(((w, k) for w, k in FD.items() if k >= a.min_function), key=lambda t: (-t[1], t[0]))
write("function_words.tsv", "form<TAB>count<TAB>ends of the parts inside (character offsets)", [(w, k, ",".join(map(str, FSEG[w].most_common(1)[0][0]))) for w, k in fd])
def typ(w, h):
    c = cls.get((w, h)) or cls.get((w, not h)); return c.most_common(1)[0][0]
forms = sorted({w for w, _ in cls})
write("function_parts.tsv", "form<TAB>type after a kanji/katakana/other character<TAB>type after a hiragana character (N: attaches to a noun, V: attaches to a predicate)", [(w, typ(w, False), typ(w, True)) for w in forms])
ctx = []
for (w, ch), c in sorted(byc.items()):
    t, k = c.most_common(1)[0]
    if is_hiragana(ch) and sum(c.values()) >= a.min_context and k / sum(c.values()) >= 0.6 and t != typ(w, True): ctx.append((w, ch, t, sum(c.values())))
write("function_context.tsv", "form<TAB>character before it<TAB>type there<TAB>count (after a hiragana character, only where it differs from function_parts.tsv)", ctx)
write("hiragana_words.tsv", "form<TAB>count", sorted(((w, k) for w, k in HD.items() if k >= a.min_hiragana), key=lambda t: (-t[1], t[0])))
