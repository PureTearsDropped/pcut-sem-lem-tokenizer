import os, re
import numpy as np
from collections import Counter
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
L=len(text); chars=sorted(set(text)); stoi={c:i for i,c in enumerate(chars)}
ids=np.array([stoi[c] for c in text],dtype=np.int64)
C={n:Counter(zip(*[ids[i:L-n+1+i] for i in range(n)])) for n in (2,3)}
logN3=np.log(L-2)
trisur=np.full(L,np.nan); geo3=np.full(L,np.nan)
for p in range(2,L):
    a,b,c=ids[p-2],ids[p-1],ids[p]
    ct=C[3].get((a,b,c),0); cab=C[2].get((a,b),0)
    if ct and cab:
        trisur[p]=-(np.log(ct)-np.log(cab)); geo3[p]=(np.log(ct)-logN3)/3
np.save('jp_trisur.npy',trisur); np.save('jp_geo3.npy',geo3)
print("saved jp_trisur.npy jp_geo3.npy")
