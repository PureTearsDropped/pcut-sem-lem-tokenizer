#!/usr/bin/env python3
"""repeat_lexicon.py — vocabulary-EM by longest-first repeat registration.
For L=32 down to 3: register exact-repeat L-grams whose occurrences aren't
already claimed by a longer entry (position-claiming = maximal-repeat dedup).
This builds a lexicon from re-occurrence, complementing the surprise detector."""
import os, re
import numpy as np
from collections import defaultdict
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from corpus import corpus_paths
def load(fn):
    raw=open(fn,'rb').read().decode('cp932',errors='ignore'); lines=raw.split('\r\n')
    dash=[i for i,ln in enumerate(lines) if re.match(r'^-{10,}$',ln)]
    start=dash[1]+1 if len(dash)>=2 else 0; end=len(lines)
    for i in range(start,len(lines)):
        if lines[i].startswith('底本'): end=i; break
    t='\n'.join(lines[start:end]); t=re.sub(r'《[^》]*》','',t); t=re.sub(r'［＃[^］]*］','',t)
    return re.sub(r'\n+','\n',t.replace('｜','')).strip()
text='\n'.join(load(f) for f in corpus_paths())
n=len(text)
claimed=np.zeros(n,bool)
lex=[]   # (word, global_count)
for L in range(32,2,-1):
    pos=defaultdict(list)
    for i in range(n-L+1):
        seg=text[i:i+L]
        if '\n' in seg: continue
        pos[seg].append(i)
    # longest-first within this length: order by count desc (more distinctive/frequent repeats first)
    for w,ps in pos.items():
        if len(ps)<2: continue
        free=[p for p in ps if not claimed[p:p+L].all()]
        if len(free)>=2:
            lex.append((w,len(ps)))
            for p in free: claimed[p:p+L]=True
print(f"corpus {n} chars -> lexicon entries {len(lex)}")
# length distribution
from collections import Counter
lenc=Counter(len(w) for w,_ in lex)
print("エントリ長分布:", {k:lenc[k] for k in sorted(lenc)})
# longest entries (distinctive phrases/names)
lex_sorted=sorted(lex,key=lambda x:-len(x[0]))
print("\n最長エントリ(固有名詞・句):")
for w,c in lex_sorted[:12]:
    print(f"  ({len(w)}字×{c}) 「{w}」")
# rare recurring, mid length = the lexicon-worthy proper-noun band
useful=[(w,c) for w,c in lex if 3<=len(w)<=6 and 2<=c<=40]
useful.sort(key=lambda x:(-len(x[0]),-x[1]))
print(f"\n希少反復(3-6字, 2-40回) = 辞書向き {len(useful)}件, 例:")
print("  "+' / '.join(f'「{w}」×{c}' for w,c in useful[:30]))
# did we capture given probe words? (pass them as CLI args; e.g. rare proper nouns)
import sys
targets=sys.argv[1:]
regset={w for w,_ in lex}
if targets: print("\n指定語の捕捉チェック:")
for t in targets:
    hits=[(w,c) for w,c in lex if t in w]
    if hits:
        best=min(hits,key=lambda x:len(x[0]))
        print(f"  {t}: ✓ 「{best[0]}」×{best[1]}")
    else:
        # count raw occurrences
        cnt=text.count(t)
        print(f"  {t}: ✗ 未登録 (原文出現{cnt}回{'=1回なので反復不可' if cnt<2 else ''})")

# --- content filter: keep entries with kanji/katakana, rare (proper-noun-like) ---
import re as _re
def is_content(w):
    if _re.search(r'[、。「」』『（）\s]',w): return False
    kanji=len(_re.findall(r'[一-鿿゠-ヿ]',w))
    return kanji>=2 and kanji/len(w)>=0.6
clean=[(w,c) for w,c in lex if 2<=len(w)<=6 and 2<=c<=60 and is_content(w)]
clean.sort(key=lambda x:-x[1])
print(f"\n=== 内容フィルタ後(漢字/カナ主体・稀)= クリーン辞書 {len(clean)}件 ===")
print("  "+' / '.join(f'「{w}」×{c}' for w,c in clean[:40]))
