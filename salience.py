#!/usr/bin/env python3
"""salience.py — user's synthesis: meaningful special chars = high freq AND high
boundary-rate. Note freq*rate = boundary_count. Rank chars; the top = the
functional/delimiter inventory. Also show that rate alone or freq alone fail."""
import os, re, glob, io, tokenize
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from corpus import corpus_paths
def report(text,gold,name):
    L=len(text); freq=Counter(text); bc=Counter()
    for p in range(L):
        if gold[p]: bc[text[p]]+=1
    rows=[]
    for c in freq:
        f=freq[c]; r=bc[c]/f; rows.append((c,f,r,f*r))
    print(f"\n◆ {name}")
    print("  freq×rate(=境界担当数)で上位:")
    for c,f,r,s in sorted(rows,key=lambda x:-x[3])[:15]:
        d={' ':'␣','\n':'⏎','\t':'⇥'}.get(c,c)
        print(f"    {d:>3} freq{f:>6} rate{r*100:>5.1f}% 担当{int(s):>6}")
    # contrast: freq-only top (includes non-special), rate-only top (includes rare)
    fonly=[( {' ':'␣','\n':'⏎'}.get(c,c) ) for c,_ ,_,_ in sorted(rows,key=lambda x:-x[1])[:8]]
    ronly=[( {' ':'␣','\n':'⏎'}.get(c,c) )+f'({int(f)})' for c,f,r,_ in sorted([x for x in rows if x[1]>=50],key=lambda x:-x[2])[:8]]
    print(f"  頻度だけ上位(雑): {' '.join(fonly)}")
    print(f"  境界率だけ上位(稀字混): {' '.join(ronly)}")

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
report(JP,gj,"日本語 漱石")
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
        r,c=t.start; pp=off[r-1]+c
        if 0<=pp<len(src): g[pp]=True
    texts.append(src); golds.append(g)
report(''.join(texts),np.concatenate(golds),"Pythonコード")
