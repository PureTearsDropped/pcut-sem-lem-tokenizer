#!/usr/bin/env python3
"""code_tok.py — apply the vocab-EM tokenizer to Python CODE. Gold = Python's
real tokenizer (tokenize module). Discover the code 'vocabulary', measure F1."""
import os, glob, io, tokenize, math
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
# --- corpus: all project .py files ---
files=sorted(glob.glob('*.py'))
texts=[]; golds=[]
for fn in files:
    src=open(fn,encoding='utf-8',errors='ignore').read()
    try:
        toks=list(tokenize.generate_tokens(io.StringIO(src).readline))
    except Exception:
        continue
    # char offsets of line starts
    lines=src.split('\n'); off=[0]
    for ln in lines: off.append(off[-1]+len(ln)+1)
    g=np.zeros(len(src),bool)
    for t in toks:
        if t.type in (tokenize.ENCODING,tokenize.NL,tokenize.NEWLINE,tokenize.INDENT,
                      tokenize.DEDENT,tokenize.ENDMARKER): continue
        r,c=t.start; pos=off[r-1]+c
        if 0<=pos<len(src): g[pos]=True
    texts.append(src); golds.append(g)
text=''.join(texts); gold=np.concatenate(golds); L=len(text)
print(f"Python corpus: {len(files)} files, {L} chars, gold(token境界)率 {gold.mean():.3f}")

# --- vocab-EM Viterbi ---
MAXL=14; MINC=4
cnt=Counter()
for Ln in range(1,MAXL+1):
    for i in range(L-Ln+1):
        seg=text[i:i+Ln]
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
def segfull(beta):
    out=[]
    for ln in text.split('\n'):
        if ln: out+=vit(ln,beta)
        out.append('\n')
    return out
for it in range(3):
    seg=segfull(0); used=Counter(w for w in seg if w!='\n'); tt=sum(used.values())
    logp={w:math.log((used[w]+0.1)/tt) for w in vocab if used[w]>0 or len(w)==1}
def f1(beta):
    seg=segfull(beta); b=np.zeros(L,bool); pos=0
    for w in seg:
        if w=='\n': pos+=1; continue
        if pos<L: b[pos]=True
        pos+=len(w)
    m=np.ones(L,bool); m[0]=False
    p=b&m; t=gold&m; tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum()
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return 2*P*R/max(P+R,1e-9),P,R,b
best=None
for beta in (0,2,4,6,8):
    F,P,R,b=f1(beta); print(f"β={beta} F1 {F:.4f} P{P:.3f} R{R:.3f}")
    if best is None or F>best[0]: best=(F,beta,b)
print(f"-> best β={best[1]} F1 {best[0]:.4f}")
# discovered vocabulary
seg=segfull(best[1]); used=Counter(w for w in seg if w.strip() and w!='\n')
print("\n発見した『コード語彙』上位:")
print("  "+' '.join(f'「{w}」' for w,_ in used.most_common(40)))
# render a snippet
b=best[2]
i=text.find('def ')
def render(lo,hi): return ''.join(('·' if b[p] else '')+text[p] for p in range(lo,hi)).replace('\n','⏎')
print("\n分割例(·が境界):")
print(render(i,i+180))

# --- why did vocab-EM fail? test char-class-transition & surprise baselines ---
print("\n=== コード境界の正体を探る ===")
def cls(c):
    if c.isalnum() or c=='_': return 'W'   # identifier/number
    if c.isspace(): return 'S'
    return 'P'                              # punctuation/operator
# char-class transition: boundary where class changes
cc=np.zeros(L,bool)
for p in range(1,L):
    if cls(text[p])!=cls(text[p-1]): cc[p]=True
def prf(b):
    m=np.ones(L,bool); m[0]=False
    p=b&m; t=gold&m; tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum()
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return 2*P*R/max(P+R,1e-9),P,R
F,P,R=prf(cc); print(f"文字クラス変化で切る     F1 {F:.4f} P{P:.3f} R{R:.3f}")
# n-gram surprise (order-4 backoff), cut at peaks rate-matched
C=[Counter() for _ in range(5)]
for nn in range(1,5):
    for i in range(L-nn+1): C[nn][text[i:i+nn]]+=1
TOT=sum(C[1].values())
sur=np.zeros(L)
for p in range(1,L):
    for nn in range(4,0,-1):
        if p-nn+1<0: continue
        ctx=text[p-nn+1:p]; full=text[p-nn+1:p+1]
        cc_=C[nn-1][ctx] if nn>1 else TOT
        if nn==1 or cc_>=2:
            num=C[nn][full]
            if num>0: sur[p]=-math.log(num/cc_); break
thr=np.quantile(sur,1-gold.mean()); sb=sur>thr
F,P,R=prf(sb); print(f"n-gram驚きで切る        F1 {F:.4f} P{P:.3f} R{R:.3f}")
# combine char-class + surprise
comb=cc|sb; F,P,R=prf(comb); print(f"文字クラス∪驚き         F1 {F:.4f} P{P:.3f} R{R:.3f}")
print(f"語彙EM(前述)           F1 {best[0]:.4f}")
