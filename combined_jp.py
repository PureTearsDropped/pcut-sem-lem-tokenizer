#!/usr/bin/env python3
"""combined_jp.py — Japanese: vocab-EM (dictionary) proposes coarse units, then
the SEDENION contextual detector splits inside them (fixes inflection). Compare
vocab-only / sedenion-only / combined."""
import os, re, math
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__))); import sys; sys.path.insert(0,'.')
from best_tokenizer import load_text, best_score
import fugashi
text=load_text(); L=len(text)
_,sed,ok=best_score()
tg=fugashi.Tagger(); gold=np.zeros(L,bool); pos=0
for line in text.split('\n'):
    p=pos
    for w in tg(line):
        s=line.find(w.surface,p-pos)
        if s<0: continue
        gold[pos+s]=True; p=pos+s+len(w.surface)
    pos+=len(line)+1
SP=int(0.9*L)

# --- vocab-EM on train, segment test ---
MAXL=8; MINC=4
tr=text[:SP]; nn=len(tr)
cnt=Counter()
for Ln in range(1,MAXL+1):
    for i in range(nn-Ln+1):
        seg=tr[i:i+Ln]
        if '\n' not in seg: cnt[seg]+=1
vocab={w:c for w,c in cnt.items() if len(w)==1 or c>=MINC}
tot=sum(vocab.values()); logp={w:math.log(max(c,1)/tot) for w,c in vocab.items()}; FLOOR=math.log(0.1/tot)
def vit(txt,beta):
    N=len(txt); dp=[-1e18]*(N+1); bk=[0]*(N+1); dp[0]=0
    for j in range(1,N+1):
        mx=-1e18; mb=1
        for Ln in range(1,min(MAXL,j)+1):
            sc=dp[j-Ln]+logp.get(txt[j-Ln:j],FLOOR if Ln==1 else -1e17)+beta
            if sc>mx: mx=sc; mb=Ln
        dp[j]=mx; bk[j]=mb
    seg=[]; j=N
    while j>0: seg.append(txt[j-bk[j]:j]); j-=bk[j]
    return seg[::-1]
def segfull(txt,beta):
    out=[]
    for ln in txt.split('\n'):
        if ln: out+=vit(ln,beta)
        out.append('\n')
    return out
for it in range(3):
    seg=segfull(tr,0); used=Counter(w for w in seg if w!='\n'); tt=sum(used.values())
    logp={w:math.log((used[w]+0.1)/tt) for w in vocab if used[w]>0 or len(w)==1}
BETA=4
# vocab boundaries on FULL text (segment per line over whole text)
vcut=np.zeros(L,bool); pos=0
for ln in text.split('\n'):
    if ln:
        for w in vit(ln,BETA):
            if pos<L: vcut[pos]=True
            pos+=len(w)
    pos+=1  # newline

# sedenion cut: threshold from TRAIN sedenion rate
trm=ok.copy(); trm[SP:]=False; tem=ok.copy(); tem[:SP]=False
gtr=gold[trm]; thr=np.quantile(sed[trm],1-gtr.mean())
scut=np.zeros(L,bool); scut[ok]=sed[ok]>thr

# combined: vocab boundaries + sedenion boundaries INSIDE vocab tokens (only add splits)
ccut=vcut.copy()
ccut[ok & (sed>thr)]=True     # union: add sedenion boundaries everywhere they fire

def f1(cutarr,mask):
    p=cutarr[mask]; t=gold[mask]
    tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum()
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return 2*P*R/max(P+R,1e-9),P,R
te=tem
for nm,c in (('vocab-EM only',vcut),('sedenion only',scut),('combined (vocab∪sed)',ccut)):
    F,P,R=f1(c,te); print(f"{nm:24s} test F1 {F:.4f} P{P:.3f} R{R:.3f} rate{c[te].mean():.3f}")

# show a passage (in-corpus sample position)
i=400
def render(cutarr,lo,hi): return ''.join(('▁' if cutarr[p] else '')+(text[p] if text[p]!='\n' else '⏎') for p in range(lo,hi))
print("\nvocab : "+render(vcut,i,i+120))
print("sed   : "+render(scut,i,i+120))
print("combo : "+render(ccut,i,i+120))
