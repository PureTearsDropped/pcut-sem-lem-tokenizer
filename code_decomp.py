#!/usr/bin/env python3
"""code_decomp.py — directional decomposition for code, done RIGHT: nearest
non-space neighbor content (fixes = whitespace) + balance test for pairs.
open=right-decompose, close=left-decompose, infix=left-right(both)-decompose."""
import os, glob
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
text=''.join(open(fn,encoding='utf-8',errors='ignore').read() for fn in sorted(glob.glob('*.py')))
L=len(text); fr=Counter(text)
def cls(c): return 'W' if (c.isalnum() or c=='_') else ('S' if c.isspace() else 'P')
def near_left(p):
    q=p-1
    while q>=0 and text[q].isspace(): q-=1
    return cls(text[q]) if q>=0 else 'S'
def near_right(p):
    q=p+1
    while q<L and text[q].isspace(): q+=1
    return cls(text[q]) if q<L else 'S'
specials=list('()[]{}=.:,+-*<>')
# balance test for pairs (ignoring string contents is hard; approximate on raw)
def balanced(X,Y):
    d=0
    for c in text:
        if c==X: d+=1
        elif c==Y:
            d-=1
            if d<0: return False
    return d==0
pairs=[]
for X,Y in [('(',')'),('[',']'),('{','}')]:
    if abs(fr[X]-fr[Y])<max(fr[X],fr[Y])*0.03 and balanced(X,Y):
        pairs.append((X,Y))
pairset={c for pr in pairs for c in pr}
print("ペア検出(釣り合い):", ' '.join(f'{X}…{Y}' for X,Y in pairs) or "なし")
print("\n文字 | 左に内容 | 右に内容 | 分解の向き")
for c in specials:
    P=[p for p in range(L) if text[p]==c]
    if len(P)<30: continue
    lw=np.mean([near_left(p)=='W' for p in P]); rw=np.mean([near_right(p)=='W' for p in P])
    if c in pairset:
        # open if content flows right (right side W, left side often name/nothing-of-content)
        role='右分解(開く)→' if rw>lw else '←左分解(閉じる)'
    elif lw>0.5 and rw>0.5: role='左右分解(中置=繋ぐ)'
    elif lw>0.5: role='←左分解(後置)'
    elif rw>0.5: role='右分解(前置)→'
    else: role='区切り'
    print(f"  {c}  |  {lw*100:>4.0f}%  |  {rw*100:>4.0f}%  | {role}")
