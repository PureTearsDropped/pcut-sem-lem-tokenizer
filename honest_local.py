#!/usr/bin/env python3
"""honest_local.py — is 98.3% real? Caveats: (1) it's OCCURRENCE coverage (freq-
dominated), (2) a CAUSAL/online local EM only captures a token from its 2ND
occurrence (first sight is always new), (3) 'captured'=available, not correctly
segmented. Recompute the honest causal number."""
import os, glob, io, tokenize
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
glob_cnt=Counter(); files=[]
for fn in sorted(glob.glob('*.py')):
    src=open(fn,encoding='utf-8',errors='ignore').read(); seq=[]
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type==tokenize.NAME: seq.append(t.string)
    except: pass
    files.append(seq)
    for w in seq: glob_cnt[w]+=1
tot=sum(len(s) for s in files)
# causal: captured if global>=40 OR token already seen earlier IN THIS FILE
cap_causal=0; first_sight=0; g_only=0
for seq in files:
    seen=set()
    for w in seq:
        g = glob_cnt[w]>=40
        local_seen = w in seen
        if g or local_seen: cap_causal+=1
        else: first_sight+=1
        if g: g_only+=1
        seen.add(w)
# type-level coverage
types=len(glob_cnt); gtypes=sum(1 for w,c in glob_cnt.items() if c>=40)
print(f"識別子出現 {tot}, 型 {types}")
print(f"① 出現ベース(頻度支配): グローバルのみ {g_only/tot*100:.1f}%")
print(f"② 型ベース: グローバル語彙が捕捉する型は {gtypes}/{types} = {gtypes/types*100:.1f}% (残り{100-gtypes/types*100:.0f}%の型は稀)")
print(f"③ 因果ローカルEM(2回目以降のみ捕捉): {cap_causal/tot*100:.1f}%")
print(f"   → 初見で捕捉できない(その場で本当に新規) {first_sight/tot*100:.1f}%")
print(f"\n前回の98.3%は非因果(初見も数えた)。因果だと{cap_causal/tot*100:.1f}%、")
print(f"残り{first_sight/tot*100:.1f}%の初見は結局カッター/lexerが切る必要がある。")
