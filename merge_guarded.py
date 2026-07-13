#!/usr/bin/env python3
"""merge_guarded.py — keep the L/R directional data (gap strength = score[p]).
Over-cut, then merge back ONLY weak-gap + frequent pairs; NEVER merge across a
strong (both-side) boundary. Directional data guards the merge."""
import os, re
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__))); import sys; sys.path.insert(0,'.')
from best_tokenizer import load_text, best_score
text=load_text(); L=len(text)
_,score,ok=best_score()
import fugashi
tg=fugashi.Tagger(); gold=np.zeros(L,bool); pos=0
for line in text.split('\n'):
    p=pos
    for w in tg(line):
        s=line.find(w.surface,p-pos)
        if s<0: continue
        gold[pos+s]=True; p=pos+s+len(w.surface)
    pos+=len(line)+1
grate=gold.mean()
cnt=Counter()
for Ln in (2,3,4,5):
    for i in range(L-Ln+1):
        seg=text[i:i+Ln]
        if '\n' not in seg: cnt[seg]+=1
def prf(b):
    m=np.ones(L,bool); m[0]=False; p=b&m; t=gold&m
    tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum()
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return 2*P*R/max(P+R,1e-9),P,R
sv=score[ok]
# directional gap strength percentile
def gap_strength_thr(pct): return np.quantile(sv,pct)

def run(over_rate, guard_pct, K):
    thr=np.quantile(sv,1-over_rate)
    guard=np.quantile(sv,guard_pct)   # gaps stronger than this are NEVER merged
    cut=np.zeros(L,bool); cut[ok]=score[ok]>thr
    b=np.zeros(L,bool); off=0
    for line in text.split('\n'):
        if line:
            n=len(line); cuts=[j for j in range(1,n) if cut[off+j]]
            toks=[]; gapsc=[]; prev=0
            for c in cuts:
                toks.append(line[prev:c]); gapsc.append(score[off+c]); prev=c
            toks.append(line[prev:n]); gapsc.append(1e9)  # sentinel end
            # merge: repeatedly find weakest mergeable gap (weak + frequent + not strong-guarded)
            changed=True
            while changed and len(toks)>1:
                changed=False; bestw=1e9; bi=-1
                for i in range(len(toks)-1):
                    g=gapsc[i]
                    if g>guard: continue                      # strong boundary: guard, never merge
                    m=toks[i]+toks[i+1]
                    if len(m)<=5 and cnt.get(m,0)>=K:
                        if g<bestw: bestw=g; bi=i             # merge weakest first
                if bi>=0:
                    toks[bi:bi+2]=[toks[bi]+toks[bi+1]]; gapsc[bi:bi+2]=[gapsc[bi+1]]; changed=True
            pos2=off
            for t in toks:
                if pos2<L: b[pos2]=True
                pos2+=len(t)
        off+=len(line)+1
    return b
# baseline
thrG=np.quantile(sv,1-grate); cutG=np.zeros(L,bool); cutG[ok]=score[ok]>thrG
F,P,R=prf(cutG); print(f"cut-only(gold率)              F1 {F:.4f} rate{cutG[ok].mean():.3f}")
for over,gp,K in ((0.75,0.55,40),(0.75,0.45,40),(0.78,0.50,60),(0.72,0.50,40)):
    b=run(over,gp,K); F,P,R=prf(b)
    print(f"over{over}/guard{gp}/K{K}  F1 {F:.4f} P{P:.3f} R{R:.3f} rate{b[ok].mean():.3f}")
b=run(0.75,0.45,40)
for probe in (sys.argv[1:] or [text[400:406], text[800:806], text[1200:1206]]):
    i=text.find(probe)
    if i>0: print("  "+''.join(('|' if b[p] else '')+text[p] for p in range(i,i+len(probe))))
