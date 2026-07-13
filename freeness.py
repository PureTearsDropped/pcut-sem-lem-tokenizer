#!/usr/bin/env python3
"""freeness.py — the user's fix: measure at the UNIT level, not char level.
freeness(x) = how often x stands ALONE as a token (vs only inside bigger tokens).
Split A|B only if BOTH A and B are free units. 私(free)+は(free)=collocation split;
ず(bound, never alone)=> keep はず. This is what char-level branching couldn't see."""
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
# EM units = fugashi tokens (idealized vocabulary). freeness = solo-token count.
solo=Counter(); total=Counter()
for line in text.split('\n'):
    for w in tg(line):
        s=w.surface
        solo[s]+=1                 # s appears as a whole token
# total occurrences (as substring) for the parts we test
def occ(x): return text.count(x)
print("部品 | 単独トークン出現 | 総出現(部分列) | 自立率 | 自立?")
for x in ['私','は','人','を','の','そ','ず','世','中','先','生','っ','い']:
    so=solo.get(x,0); to=occ(x); fr=so/to if to else 0
    print(f" {x}  | {so:>6} | {to:>6} | {fr*100:>5.1f}% | {'自立(free)' if fr>0.3 else '束縛(bound)'}")
print("\n=> 分割判定: 両部品が自立なら切る / 片方が束縛なら語として保つ")
for a,b,tag in [('私','は','私は'),('人','を','人を'),('は','ず','はず'),('そ','の','その'),('先','生','先生')]:
    fa=solo.get(a,0)/max(occ(a),1); fb=solo.get(b,0)/max(occ(b),1)
    dec='切る(連語)' if fa>0.3 and fb>0.3 else '保つ(語)'
    print(f"  {tag}: {a}自立{fa*100:.0f}% {b}自立{fb*100:.0f}% -> {dec}")
