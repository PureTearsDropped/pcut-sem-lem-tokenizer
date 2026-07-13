#!/usr/bin/env python3
"""code_freq.py — in code, the boundary-marking chars ( ) { } = ; are FREQUENT
(opposite of natural language where rare=content=boundary). Show freq-polarity
inversion, and that char-CLASS (not freq magnitude) is what separates."""
import os, glob, io, tokenize, math
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
texts=[]; golds=[]
for fn in sorted(glob.glob('*.py')):
    src=open(fn,encoding='utf-8',errors='ignore').read()
    try: toks=list(tokenize.generate_tokens(io.StringIO(src).readline))
    except Exception: continue
    lines=src.split('\n'); off=[0]
    for ln in lines: off.append(off[-1]+len(ln)+1)
    g=np.zeros(len(src),bool)
    for t in toks:
        if t.type in (tokenize.ENCODING,tokenize.NL,tokenize.NEWLINE,tokenize.INDENT,tokenize.DEDENT,tokenize.ENDMARKER): continue
        r,c=t.start; pos=off[r-1]+c
        if 0<=pos<len(src): g[pos]=True
    texts.append(src); golds.append(g)
text=''.join(texts); gold=np.concatenate(golds); L=len(text)
fr=Counter(text)
# per-char: frequency and P(token-boundary starts at this char)
bcount=Counter(); tcount=Counter()
for p in range(L):
    tcount[text[p]]+=1
    if gold[p]: bcount[text[p]]+=1
print("最頻文字と『その文字が境界である率』:")
print(f"{'字':>4} {'頻度':>7} {'境界率':>7}")
for c,_ in fr.most_common(22):
    disp={' ':'␣','\n':'⏎','\t':'⇥'}.get(c,c)
    print(f"{disp:>4} {tcount[c]:>7} {bcount[c]/tcount[c]*100:>6.1f}%")

def prf(b):
    m=np.ones(L,bool); m[0]=False; p=b&m; t=gold&m
    tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum()
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return 2*P*R/max(P+R,1e-9)
tot=L
scoreT=np.array([-math.log(fr[c]/tot) for c in text])   # rare=high
def f1_rate(score):
    m=np.ones(L,bool); m[0]=False; thr=np.quantile(score[m],1-gold[m].mean())
    return prf((score>thr)&m)
print(f"\n稀な字で切る(自然言語式)   F1 {f1_rate(scoreT):.4f}")
print(f"頻出な字で切る(逆極性)     F1 {f1_rate(-scoreT):.4f}")
# punctuation-class: cut AT any non-alnum/non-space char (operators/brackets)
punc=np.array([not (c.isalnum() or c=='_' or c.isspace()) for c in text])
print(f"記号文字の所で切る         F1 {prf(punc):.4f}")
# boundary chars' frequency rank
print(f"\n境界記号の頻度: " + ' '.join(f'{c}={fr[c]}' for c in '()=:.,[]{}' if c in fr))
