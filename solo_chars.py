#!/usr/bin/env python3
"""solo_chars.py — a char that frequently appears as a STANDALONE 1-char token is
a functional/special element (particle / operator / punctuation). Discover them by
'solo rate' = (times it's a length-1 token) / (total occurrences)."""
import os, re, glob, io, tokenize
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from corpus import corpus_paths
def solo_table(text, gold, name, topn=22, minfreq=200):
    L=len(text); freq=Counter(text); solo=Counter()
    # tokens = spans between boundaries
    bpos=[p for p in range(L) if gold[p]]+[L]
    prev=0
    starts=[p for p in range(L) if gold[p]]
    # build spans
    idx=sorted(set([0]+starts+[L]))
    for a,b in zip(idx,idx[1:]):
        if b-a==1: solo[text[a]]+=1
    rows=[(c,freq[c],solo[c]/freq[c]) for c in freq if freq[c]>=minfreq]
    rows.sort(key=lambda x:-x[2])
    print(f"\n◆ {name}: 単独1文字トークンになりやすい字(頻度≥{minfreq})")
    print(f"  {'字':>3} {'頻度':>7} {'単独率':>7}")
    for c,f,r in rows[:topn]:
        disp={' ':'␣','\n':'⏎','\t':'⇥'}.get(c,c)
        print(f"  {disp:>3} {f:>7} {r*100:>6.1f}%")

# Japanese (fugashi gold)
def load_jp(fn):
    raw=open(fn,'rb').read().decode('cp932',errors='ignore'); lines=raw.split('\r\n')
    dash=[i for i,ln in enumerate(lines) if re.match(r'^-{10,}$',ln)]
    st=dash[1]+1 if len(dash)>=2 else 0; en=len(lines)
    for i in range(st,len(lines)):
        if lines[i].startswith('底本'): en=i; break
    t='\n'.join(lines[st:en]); t=re.sub(r'《[^》]*》','',t); t=re.sub(r'［＃[^］]*］','',t)
    return re.sub(r'\n+','\n',t.replace('｜','')).strip()
JP='\n'.join(load_jp(f) for f in corpus_paths())
import fugashi; tg=fugashi.Tagger(); gj=np.zeros(len(JP),bool); pos=0
for line in JP.split('\n'):
    p=pos
    for w in tg(line):
        s=line.find(w.surface,p-pos)
        if s<0: continue
        gj[pos+s]=True; p=pos+s+len(w.surface)
    pos+=len(line)+1
solo_table(JP,gj,"日本語 漱石(fugashi正解)")

# Code (Python tokenize gold)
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
        r,c=t.start; p=off[r-1]+c
        if 0<=p<len(src): g[p]=True
    texts.append(src); golds.append(g)
CO=''.join(texts); gc=np.concatenate(golds)
solo_table(CO,gc,"Pythonコード(tokenize正解)")
