#!/usr/bin/env python3
"""char_roles.py — distinguish the STRUCTURAL ROLE of special chars unsupervised:
(A) BALANCE test -> matched pairs ( ) [ ] { } 「」  (open/close, nesting)
(B) content-left vs content-right asymmetry -> open / close / infix / terminator
Ties to sedenion non-commutativity: open binds right, close binds left, infix symmetric."""
import os, re, glob, io, tokenize
import numpy as np
from collections import Counter
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from corpus import corpus_paths
def analyze(text,name,is_content,specials):
    L=len(text); fr=Counter(text)
    print(f"\n◆ {name}")
    # (A) balance test: X opens, Y closes, depth never<0, ends 0, counts ~equal
    print("  【対の検出(釣り合い)】")
    found=set()
    for X in specials:
        for Y in specials:
            if X>=Y: continue
            if abs(fr[X]-fr[Y])>max(fr[X],fr[Y])*0.02: continue
            depth=0; ok=True
            for c in text:
                if c==X: depth+=1
                elif c==Y:
                    depth-=1
                    if depth<0: ok=False; break
            if ok and depth==0 and fr[X]>50:
                print(f"    「{X}」…「{Y}」 = 対 (各{fr[X]}回, 開/閉)"); found|={X,Y}
    # (B) content-left / content-right rate for each special
    print("  【左右の内容付き率 → 役割】")
    for c in specials:
        idxs=[i for i in range(L) if text[i]==c]
        if len(idxs)<50: continue
        Lc=np.mean([is_content(text[i-1]) for i in idxs if i>0])
        Rc=np.mean([is_content(text[i+1]) for i in idxs if i<L-1])
        if c in found:
            role='開き括弧' if Rc>Lc+0.15 else ('閉じ括弧' if Lc>Rc+0.15 else '対')
        elif Lc>0.5 and Rc>0.5: role='中置(左右を繋ぐ)'
        elif Lc>0.5 and Rc<0.3: role='終端/後置'
        elif Rc>0.5 and Lc<0.3: role='前置'
        else: role='区切り'
        print(f"    「{c}」 左に内容{Lc*100:>4.0f}% 右に内容{Rc*100:>4.0f}% → {role}")

# Python code
texts=[]
for fn in sorted(glob.glob('*.py')):
    try: texts.append(open(fn,encoding='utf-8',errors='ignore').read())
    except: pass
CO=''.join(texts)
def cpy(c): return c.isalnum() or c=='_'
analyze(CO,"Pythonコード",cpy,list('()[]{}=:.,+*-<>'))

# Japanese
def load_jp(fn):
    raw=open(fn,'rb').read().decode('cp932',errors='ignore'); lines=raw.split('\r\n')
    dash=[i for i,ln in enumerate(lines) if re.match(r'^-{10,}$',ln)]
    st=dash[1]+1 if len(dash)>=2 else 0; en=len(lines)
    for i in range(st,len(lines)):
        if lines[i].startswith('底本'): en=i; break
    t='\n'.join(lines[st:en]); t=re.sub(r'《[^》]*》','',t); t=re.sub(r'［＃[^］]*］','',t)
    return re.sub(r'\n+','\n',t.replace('｜','')).strip()
JP='\n'.join(load_jp(f) for f in corpus_paths())
def cjp(c): return bool(re.match(r'[一-鿿ぁ-んァ-ヶ0-9A-Za-z]',c))
analyze(JP,"日本語 漱石",cjp,list('「」、。（）の は を に が'))
