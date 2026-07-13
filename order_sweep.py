#!/usr/bin/env python3
"""order_sweep.py — does LONGER-context binding actually beat bigram? Boundary =
-logP(c | prev k chars), k=1..6. If it plateaus, my 'longer context raises the
ceiling' claim is WRONG (consistent with the session's locality finding), and the
0.867 must come from COMBINING independent signals, not context length."""
import os, re, math
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from corpus import corpus_paths
def load(fn):
    raw=open(fn,'rb').read().decode('cp932',errors='ignore'); lines=raw.split('\r\n')
    dash=[i for i,ln in enumerate(lines) if re.match(r'^-{10,}$',ln)]
    st=dash[1]+1 if len(dash)>=2 else 0; en=len(lines)
    for i in range(st,len(lines)):
        if lines[i].startswith('底本'): en=i; break
    t='\n'.join(lines[st:en]); t=re.sub(r'《[^》]*》','',t); t=re.sub(r'［＃[^］]*］','',t)
    return re.sub(r'\n+','\n',t.replace('｜','')).strip()
text='\n'.join(load(f) for f in corpus_paths())
L=len(text)
import fugashi
tg=fugashi.Tagger(); gold=np.zeros(L,bool); pos=0
for line in text.split('\n'):
    p=pos
    for w in tg(line):
        s=line.find(w.surface,p-pos)
        if s<0: continue
        gold[pos+s]=True; p=pos+s+len(w.surface)
    pos+=len(line)+1
V=len(set(text))
C=[Counter() for _ in range(8)]
for k in range(1,8):
    for i in range(L-k+1):
        seg=text[i:i+k]
        if '\n' not in seg: C[k][seg]+=1
def surp_k(K):
    # -logP(c | prev K chars) with backoff to shorter when unseen
    sc=np.full(L,np.nan)
    for p in range(1,L):
        for k in range(K,0,-1):
            if p-k<0: continue
            ctx=text[p-k:p]; full=text[p-k:p+1]
            cc=C[k].get(ctx,0)
            if k==1 or cc>=3:
                num=C[k+1].get(full,0) if k+1<8 else 0
                num=C[k].get(full,0) if False else num
                # use C[k... ] properly: P(c|ctx)=C_{k+1}(ctx+c)/C_k(ctx)
                cnum=C[k+1].get(full,0)
                if cc>0 and cnum>0: sc[p]=-math.log(cnum/cc); break
        if np.isnan(sc[p]): sc[p]=-math.log(1/V)
    return sc
def f1(sc):
    m=np.ones(L,bool); m[0]=False; ok=~np.isnan(sc)&m
    thr=np.quantile(sc[ok],1-gold[ok].mean()); b=(sc>thr)&ok; t=gold&ok
    tp=(b&t).sum(); fp=(b&~t).sum(); fn=(~b&t).sum()
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return 2*P*R/max(P+R,1e-9)
print("文脈長K | -logP(c|前K字) の境界F1")
for K in (1,2,3,4,5,6):
    print(f"  K={K} : {f1(surp_k(K)):.4f}")
print("\n(参考) バイグラムPMI結合 0.777 / 8信号アンサンブル 0.867")
