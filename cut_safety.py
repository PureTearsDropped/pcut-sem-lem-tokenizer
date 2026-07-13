#!/usr/bin/env python3
"""cut_safety.py — is a function char SAFE to cut blindly? = 1 - (word-internal rate).
を is always a particle (safe root cut); は appears inside words (needs EM/context)."""
import os, re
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
import fugashi
tg=fugashi.Tagger()
words=Counter()
for line in text.split('\n'):
    for w in tg(line): words[w.surface]+=1
tot=Counter(text)
print("文字 | 総数 | 単独語(=助詞)率 | 語中に埋まる率 | 埋まる語の例")
for c in 'をはのにがでもとへ':
    solo=words.get(c,0)
    inside=sum(cnt for w,cnt in words.items() if len(w)>1 and c in w)
    occ=tot[c]
    ex=[w for w,cnt in words.most_common() if len(w)>1 and c in w][:6]
    print(f" {c}  | {occ:>6} | {solo/occ*100:>5.1f}% | {inside/occ*100:>5.1f}% | {' '.join(ex)}")
