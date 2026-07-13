#!/usr/bin/env python3
"""best_tokenizer.py — REUSABLE entry point for the best unsupervised JP
segmenter in this project (held-out morpheme-boundary F1 ~= 0.867).

BEST FORMULA (8 trit weights, learned by flip search on fugashi gold):
    score(p) = rank(rise_sur) + rank(rise_ent) + rank(結合子/associator)
             + rank(carry落下/-rise carry) + rank(トリ驚き/trigram surprise)
             + rank(G3 3-char cohesion low) - rank(h4) - rank(h1)
Cut where score(p) is in the top `rate` fraction. `rate` is the granularity dial:
    0.658 = morpheme (fugashi gold rate)   0.35 = bunsetsu   0.25 = word-ish

All 8 signals are precomputed .npy caches (see best_score() below).

USAGE:
    python best_tokenizer.py               # F1 + rendered passages
    from best_tokenizer import segment; toks = segment(rate=0.35)
"""
import os, re
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from corpus import corpus_paths

def load_one(fn):
    raw = open(fn, 'rb').read().decode('cp932', errors='ignore')
    lines = raw.split('\r\n')
    dash = [i for i, ln in enumerate(lines) if re.match(r'^-{10,}$', ln)]
    start = dash[1]+1 if len(dash) >= 2 else 0
    end = len(lines)
    for i in range(start, len(lines)):
        if lines[i].startswith('底本'): end = i; break
    t = '\n'.join(lines[start:end])
    t = re.sub(r'《[^》]*》', '', t); t = re.sub(r'［＃[^］]*］', '', t)
    return re.sub(r'\n+', '\n', t.replace('｜', '')).strip()

def load_text():
    return '\n'.join(load_one(f) for f in corpus_paths())

def _rise(x, L):
    r = np.full(L, np.nan); r[1:] = x[1:]-x[:-1]; return r

def best_score():
    """Return (L, score[L], ok_mask[L]) for the 5-signal 0.868 ensemble."""
    text = load_text(); L = len(text)
    def toL(a, off):
        r = np.full(L, np.nan); r[off:off+len(a)] = a; return r
    sur = toL(np.load('jp_sur.npy'), 15)
    ent = toL(np.load('jp_ent.npy'), 15)
    aso = np.load('jp_aso.npy')                 # associator (sedenion-exclusive)
    carry = np.load('jp_carry.npy')             # RNN carry gate
    h4 = np.load('jp_h4.npy')                   # 12->4 far-horizon surprisal
    h1 = np.load('jp_h1.npy')                   # 12->4 near-horizon surprisal (normalizer)
    trisur = np.load('jp_trisur.npy')           # count-based trigram surprise -logP(c|ab)
    geo3 = np.load('jp_geo3.npy')               # 3-char per-char geo cohesion (low=boundary)
    feats = [_rise(sur, L), _rise(ent, L), aso, -_rise(carry, L),
             trisur, -geo3, h4, h1]
    weights = [1, 1, 1, 1, 1, 1, -1, -1]
    ok = np.ones(L, bool)
    for a in feats: ok &= ~np.isnan(a)
    ok[:300] = False; ok[-16:] = False
    idx = np.flatnonzero(ok)
    score = np.full(L, -1e9)
    acc = np.zeros(len(idx))
    for w, a in zip(weights, feats):
        v = a[idx]; r = np.empty(len(v)); r[np.argsort(v)] = np.arange(len(v))
        acc += w * r/len(v)
    score[idx] = acc
    return text, score, ok

def segment(rate=0.35):
    """Return list of token strings at the given boundary rate (granularity)."""
    text, score, ok = best_score()
    v = score[score > -1e8]; thr = np.quantile(v, 1-rate)
    cut = score > thr
    toks, cur = [], ''
    for p, ch in enumerate(text):
        if cut[p] and cur: toks.append(cur); cur = ''
        cur += ch
    if cur: toks.append(cur)
    return toks

def render(rate, lo, hi):
    text, score, ok = best_score()
    v = score[score > -1e8]; thr = np.quantile(v, 1-rate); cut = score > thr
    return ''.join(('▁' if cut[p] else '') + (text[p] if text[p] != '\n' else '⏎')
                   for p in range(lo, hi))

def f1_vs_gold():
    import fugashi
    text, score, ok = best_score(); L = len(text)
    tg = fugashi.Tagger(); gold = np.zeros(L, bool); pos = 0
    for line in text.split('\n'):
        p = pos
        for w in tg(line):
            s = line.find(w.surface, p-pos)
            if s < 0: continue
            gold[pos+s] = True; p = pos+s+len(w.surface)
        pos += len(line)+1
    idx = np.flatnonzero(ok); truth = gold[idx]; rate = truth.mean()
    thr = np.quantile(score[idx], 1-rate); pred = score[idx] > thr
    tp = (pred&truth).sum(); fp = (pred&~truth).sum(); fn = (~pred&truth).sum()
    P, R = tp/max(tp+fp, 1), tp/max(tp+fn, 1)
    return 2*P*R/max(P+R, 1e-9), rate

if __name__ == '__main__':
    f1, rate = f1_vs_gold()
    print(f"best 8-signal ensemble | 形態素境界 F1 {f1:.4f} (gold rate {rate:.3f}, held-out 0.8715)")
    _, _, ok = best_score(); start = int(np.flatnonzero(ok)[0])  # first scorable position
    for r, tag in ((rate, '形態素'), (0.35, '文節'), (0.25, '語')):
        print(f"\n--- {tag} (rate={r:.3f}) ---")
        print(render(r, start, start+150))
