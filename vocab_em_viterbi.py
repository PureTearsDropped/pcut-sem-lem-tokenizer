#!/usr/bin/env python3
"""vocab_em_viterbi.py — engine ② の本体: 語彙EM（SentencePiece-Unigram方式）。

反復する部分文字列から語彙を種付けし、EM（Viterbi分割→使用語recount→再推定）で
語確率を推定、最終Viterbiで分割する。辞書があると、驚き（予測の崩れ）が平坦でも
「私は」→「私|は」のように語境界を復元できる。孤立語ほど強く、膠着語(日本語)では
①カッターに負けるが②の実装として同梱。

正解は fugashi/unidic の形態素境界。コーパスは corpus.py 経由（SEDTOK_CORPUS / corpus.txt）。
言語・コーパスに一切ハードコードなし。

USAGE:
    python vocab_em_viterbi.py                 # 日本語コーパスでEM+β掃引
    python vocab_em_viterbi.py 私はその人を そのうち   # 追加プローブを分割表示
"""
import os, re, math, sys
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from corpus import load

import fugashi
tg = fugashi.Tagger()
raw = load()
# 正解境界（fugashi）と、改行を除いた連結テキストを同時に構築
text = ''; gold_pos = []
for line in raw.split('\n'):
    if not line.strip(): continue
    base = len(text); p = 0
    for w in tg(line):
        s = line.find(w.surface, p)
        if s < 0: continue
        gold_pos.append(base + s); p = s + len(w.surface)
    text += line
n = len(text); gold = np.zeros(n, bool)
for m in gold_pos:
    if 0 <= m < n: gold[m] = True
print(f"日本語 {n} 字, gold形態素 {int(gold.sum())} 語, 境界率 {gold.mean():.3f}")

MAXL = 6; MINC = 5
# seed vocab: 部分文字列 len 1..MAXL で count>=MINC（1文字は被覆のため全部残す）
cnt = Counter()
for Ln in range(1, MAXL + 1):
    for i in range(n - Ln + 1): cnt[text[i:i+Ln]] += 1
vocab = {w: c for w, c in cnt.items() if len(w) == 1 or c >= MINC}
print(f"seed vocab {len(vocab)} (含1文字)")
tot = sum(vocab.values()); logp = {w: math.log(c/tot) for w, c in vocab.items()}
FLOOR = math.log(0.1 / tot)

def viterbi(txt, logp, beta=0.0):
    N = len(txt); dp = [-1e18]*(N+1); back = [0]*(N+1); dp[0] = 0.0
    for j in range(1, N+1):
        for Ln in range(1, min(MAXL, j)+1):
            w = txt[j-Ln:j]
            sc = dp[j-Ln] + logp.get(w, FLOOR if Ln == 1 else -1e17) + beta
            if sc > dp[j]: dp[j] = sc; back[j] = Ln
        if dp[j] < -1e16:  # 強制1文字
            dp[j] = dp[j-1] + FLOOR + beta; back[j] = 1
    seg = []; j = N
    while j > 0: Ln = back[j]; seg.append(txt[j-Ln:j]); j -= Ln
    return seg[::-1]

def segment_all(logp, beta=0.0):
    out = []
    for b in range(0, n, 2000):
        out += viterbi(text[b:min(b+2000, n)], logp, beta)
    return out

def f1_of(seg):
    b = np.zeros(n, bool); pos = 0
    for w in seg: b[pos] = True; pos += len(w)
    tp = (b & gold).sum(); fp = (b & ~gold).sum(); fn = (~b & gold).sum()
    P = tp/max(tp+fp, 1); R = tp/max(tp+fn, 1)
    return 2*P*R/max(P+R, 1e-9), P, R

# EM: 分割 -> recount -> 再推定 -> 刈込
for it in range(4):
    seg = segment_all(logp)
    used = Counter(seg); tot = sum(used.values())
    logp = {w: math.log((used[w]+0.1)/tot) for w in vocab if used[w] > 0 or len(w) == 1}
    F, P, R = f1_of(seg)
    print(f"EM iter{it}: vocab{len(logp)} 境界F1 {F:.4f} P{P:.3f} R{R:.3f}")

# 語ボーナスβ掃引（unigramの長語バイアスを相殺して分割を促す）
print("\n=== 語ボーナスβ掃引(分割を促す) ===")
bestb = None
for beta in (0, 1, 2, 3, 4, 6):
    seg = segment_all(logp, beta)
    F, P, R = f1_of(seg)
    print(f"  β={beta:>2} 境界F1 {F:.4f} P{P:.3f} R{R:.3f}")
    if bestb is None or F > bestb[0]: bestb = (F, beta)
print(f"-> best β={bestb[1]} F1 {bestb[0]:.4f}")

# プローブの分割（CLI引数、無指定はコーパス由来のサンプル）
probes = sys.argv[1:] or [text[400:407], text[4000:4007], text[12000:12008]]
print(f"\n難所の分割 (best β={bestb[1]}):")
for probe in probes:
    print(f"  {probe} -> {'|'.join(viterbi(probe, logp, bestb[1]))}")

# 割り残された塊（gold語を2つ以上跨ぐEMトークン）を分類 = MWE/固有名詞か
print(f"\n=== 割り残し塊(gold境界を内部に含むEMトークン) (β={bestb[1]}) ===")
seg = []; pos_list = []; pos = 0
for bb in range(0, n, 2000):
    for w in viterbi(text[bb:min(bb+2000, n)], logp, bestb[1]):
        seg.append(w); pos_list.append(pos); pos += len(w)
PARTICLES = set('はがをにでとへものやからまでよりねなぞかもばし')  # 主要な機能要素(1字)
def is_grammatical(pieces):
    return all(len(pc) == 1 or all(c in PARTICLES for c in pc) for pc in pieces)
under = Counter()
for w, p0 in zip(seg, pos_list):
    internal = [q for q in range(p0+1, min(p0+len(w), n)) if gold[q]]
    if internal:
        cuts = [0] + [q-p0 for q in internal] + [len(w)]
        pieces = [w[cuts[i]:cuts[i+1]] for i in range(len(cuts)-1)]
        under['·'.join(pieces)] += 1
tot_under = sum(under.values())
print("頻出の割り残し塊:")
for disp, c in under.most_common(20):
    mark = '◎機能定型' if is_grammatical(disp.split('·')) else ''
    print(f"  「{disp}」×{c} {mark}")
fm = sum(c for d, c in under.items() if is_grammatical(d.split('·')))
print(f"\n割り残し塊のうち機能要素だけの定型: {fm/max(tot_under,1)*100:.1f}% "
      f"(残りは固有名詞連接/長語など = 「形態素的に正しい境界≠良いトークン」)")
