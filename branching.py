#!/usr/bin/env python3
"""branching.py — what distinguishes 私は(collocation, split) from はず(word, keep)?
NOT frequency (私は 1397 > はず 139), NOT PMI (私は +3.06 high). It's BRANCHING
DIVERSITY: a boundary sits where BOTH sides combine with many different chars."""
import os, re, math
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
right=Counter(zip(text[:-1],text[1:]))   # (a,b): a then b
def Hright(a):  # entropy of char AFTER a (how many things follow a)
    d=Counter(); 
    for (x,y),c in right.items():
        if x==a: d[y]=c
    tot=sum(d.values()); 
    return -sum((c/tot)*math.log2(c/tot) for c in d.values()), len(d), tot
def Hleft(b):   # entropy of char BEFORE b (how many things precede b)
    d=Counter()
    for (x,y),c in right.items():
        if y==b: d[x]=c
    tot=sum(d.values())
    return -sum((c/tot)*math.log2(c/tot) for c in d.values()), len(d), tot
print("境界候補ごとの、左右の分岐(=どれだけ多様な字と組むか)")
print(f"{'境界':>8} | 左字の右分岐 | 右字の左分岐 | 判定")
cases=[('私','は','私|は'),('は','ず','は|ず(=はず)'),('人','を','人|を'),
       ('そ','の','そ|の(=その)'),('世','の','世|の'),('先','生','先|生')]
for a,b,tag in cases:
    hr,nr,_=Hright(a); hl,nl,_=Hleft(b)
    verdict='境界(両側多様)' if (hr>2 and hl>2) else '語内(片側が縛られる)'
    print(f"{tag:>10} | {a}→{hr:>4.1f}bit({nr:>3}種) | {b}←{hl:>4.1f}bit({nl:>3}種) | {verdict}")
