#!/usr/bin/env python3
"""show_directional.py — the sedenion tokenizer outputs, per char, LEFT-cut and
RIGHT-cut independently (L=score[p], R=score[p+1]). => 4 structural classes:
both(isolated) / right-only(attaches-left) / left-only(attaches-right) / neither."""
import os
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); import sys; sys.path.insert(0,'.')
from best_tokenizer import load_text, best_score
text=load_text(); L=len(text)
_,score,ok=best_score()
v=score[score>-1e8]; thr=np.quantile(v,1-0.5)   # 中間粒度
def Lcut(p): return ok[p] and score[p]>thr        # cut before p
def Rcut(p): return p+1<L and ok[p+1] and score[p+1]>thr  # cut after p
def render(lo,hi):
    out=[]
    for p in range(lo,hi):
        c=text[p] if text[p]!='\n' else '⏎'
        l,r=Lcut(p),Rcut(p)
        if l and r: out.append(f'【{c}】')      # 両側=孤立
        elif r:     out.append(f'{c}◂')          # 右だけ=左に付く
        elif l:     out.append(f'▸{c}')          # 左だけ=右に付く
        else:       out.append(c)                 # 内部
    return ''.join(out)
def table(s):
    i=text.find(s,400)
    if i<0: i=text.find(s)
    print(f"◆ {s}")
    print("  記号: 【x】=両側切る(孤立)  x◂=右で切る(左に付く)  ▸x=左で切る(右に付く)  x=内部")
    print("  "+render(i,i+len(s)))
    print("  字別:")
    for p in range(i,i+len(s)):
        c=text[p]; l,r=Lcut(p),Rcut(p)
        cls='両側(孤立)' if l and r else ('右切り→左結合' if r else ('左切り→右結合' if l else '内部'))
        print(f"    {c}  L(左){score[p]:.2f}{'✂' if l else ' '}  R(右){score[p+1] if p+1<L else 0:.2f}{'✂' if r else ' '}  = {cls}")
    print()
for _s in (sys.argv[1:] or [text[400:412], text[4000:4012]]):
    table(_s)
