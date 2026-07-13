#!/usr/bin/env python3
"""show_tree_jp.py — real Japanese sentences segmented as a top-down binary TREE
(strongest sedenion boundary = highest split), preserving split order/hierarchy."""
import os
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); import sys; sys.path.insert(0,'.')
from best_tokenizer import load_text, best_score
text=load_text(); L=len(text)
_,score,ok=best_score()
v=score[score>-1e8]; T=np.quantile(v,1-0.5)      # stop threshold ~ 中間粒度

def build(i,j):
    if j-i<=1: return text[i:j]
    seg=score[i+1:j]
    k=i+1+int(np.argmax(seg))
    if score[k]<T: return text[i:j]
    return (build(i,k), build(k,j), score[k])
def bracket(t):
    if isinstance(t,str): return t
    return '('+bracket(t[0])+'·'+bracket(t[1])+')'
def leaves(t):
    if isinstance(t,str): return [t]
    return leaves(t[0])+leaves(t[1])
def tree_lines(t,depth=0):
    if isinstance(t,str):
        return [('  '*depth)+'└ '+t]
    out=[('  '*depth)+f'┬ [{"".join(leaves(t))}]  (割れ目 驚き{t[2]:.2f})']
    out+=tree_lines(t[0],depth+1)
    out+=tree_lines(t[1],depth+1)
    return out

sentences=sys.argv[1:] or [l for l in text[400:].split('\n') if 8<=len(l)<=40][:3]
for s in sentences:
    i=text.find(s,400)
    if i<0: i=text.find(s)
    if i<0: continue
    j=i+len(s)
    t=build(i,j)
    print(f"◆ 「{s}」")
    print("  括弧: "+bracket(t))
    print("  木:")
    for ln in tree_lines(t,2): print("  "+ln)
    print()
