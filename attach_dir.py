#!/usr/bin/env python3
import os
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); import sys; sys.path.insert(0,'.')
from best_tokenizer import load_text, best_score
text=load_text(); L=len(text)
_,score,ok=best_score()
# precompute rank of every position's score once
rk=np.full(L,np.nan); v=score[ok]; order=np.argsort(v)
rr=np.empty(len(v)); rr[order]=np.arange(len(v)); rk[ok]=rr/len(v)
arr=np.array(list(text))
print("文字  前境界 後境界   Δ    付着方向")
for c in list('はをのにがでもとへ「」、。（'):
    P=np.array([p for p in range(1,L-1) if arr[p]==c and ok[p] and ok[p+1]])
    if len(P)<50: continue
    before=np.nanmean(rk[P]); after=np.nanmean(rk[P+1]); d=after-before
    role=('← 左に付く(後置助詞/閉)' if d>0.06 else ('右に付く(前置/開き) →' if d<-0.06 else '両側=中置(連結)'))
    print(f"「{c}」  {before:.2f}   {after:.2f}  {d:+.2f}   {role}")
