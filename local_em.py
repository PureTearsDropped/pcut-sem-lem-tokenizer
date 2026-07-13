#!/usr/bin/env python3
"""local_em.py — user's insight: a globally-rare (hapax-ish) identifier RECURS
within its own file/scope. So an inference-time LOCAL vocabulary (per file/convo)
captures the open class that a global EM misses. Verify: do globally-rare names
repeat locally?"""
import os, glob, io, tokenize
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
files=sorted(glob.glob('*.py'))
glob_cnt=Counter()
per_file=[]
for fn in files:
    src=open(fn,encoding='utf-8',errors='ignore').read()
    names=Counter()
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type==tokenize.NAME: names[t.string]+=1
    except: pass
    per_file.append(names)
    for w,c in names.items(): glob_cnt[w]+=c

# For each NAME occurrence, is it captured by GLOBAL vocab (>=40) or LOCAL (>=2 in its file)?
tot=0; gcap=0; lcap=0; either=0
rare_local_examples=[]
for names in per_file:
    for w,c in names.items():
        tot+=c
        g = glob_cnt[w]>=40
        l = c>=2                      # appears >=2 times in THIS file -> local vocab catches it
        if g: gcap+=c
        if l: lcap+=c
        if g or l: either+=c
        if (not g) and l and glob_cnt[w]<40:   # globally rare but locally repeated
            rare_local_examples.append((w,c,glob_cnt[w]))
print(f"識別子の総出現 {tot}")
print(f"  グローバル語彙(≥40)で捕捉      {gcap/tot*100:.1f}%")
print(f"  ローカル語彙(自ファイル≥2)で捕捉 {lcap/tot*100:.1f}%")
print(f"  どちらかで捕捉                {either/tot*100:.1f}%")
# of the globally-rare occurrences, how many are locally repeated?
rare_tot=sum(c for names in per_file for w,c in names.items() if glob_cnt[w]<40)
rare_loc=sum(c for names in per_file for w,c in names.items() if glob_cnt[w]<40 and c>=2)
print(f"\nグローバル稀(<40)な識別子の出現 {rare_tot} のうち、自ファイル内で反復するもの {rare_loc/rare_tot*100:.1f}%")
ex=sorted(set(rare_local_examples),key=lambda x:-x[1])[:12]
print("グローバル稀×ローカル頻出な例(語, 自ファイル回数, 全体回数):")
for w,c,g in ex: print(f"  {w}: 自ファイル{c}回 / 全体{g}回")
