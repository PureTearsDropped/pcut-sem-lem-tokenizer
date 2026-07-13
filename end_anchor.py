#!/usr/bin/env python3
"""end_anchor.py — user's asymmetric rule: cut AFTER char t when
(a) t is well-explained by its LEFT (bindL high = completed), and
(b) the NEXT slot's distribution is near-average (context can't pick it).
Fixes: '。' becomes anchorable (predictable-from-left = completion evidence),
'じ' in おやじ stops being cut-before (ignorance no longer read as severance)."""
import os, sys, re
from corpus import corpus_paths
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import fugashi
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hypercomplex import cd_omega, structure_tensor
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load(fn):
    raw = open(fn, 'rb').read().decode('cp932', errors='ignore')
    lines = raw.split('\r\n')
    dash = [i for i, ln in enumerate(lines) if re.match(r'^-{10,}$', ln)]
    start = dash[1]+1 if len(dash) >= 2 else 0
    end = len(lines)
    for i in range(start, len(lines)):
        if lines[i].startswith('底本'): end = i; break
    t = '\n'.join(lines[start:end])
    t = re.sub(r'《[^》]*》', '', t); t = re.sub(r'［＃[^］]*］', '', t)
    return re.sub(r'\n+', '\n', t.replace('｜','')).strip()

text = '\n'.join(load(f) for f in
    corpus_paths())
chars = sorted(set(text)); V = len(chars)
stoi = {c:i for i,c in enumerate(chars)}
ids = np.array([stoi[c] for c in text])
tagger = fugashi.Tagger()
gold = np.zeros(len(text), bool)
pos = 0
for line in text.split('\n'):
    p = pos
    for w in tagger(line):
        s = line.find(w.surface, p-pos)
        if s < 0: continue
        gold[pos+s] = True; p = pos+s+len(w.surface)
    pos += len(line)+1

M, d = 16, 32
T16 = torch.from_numpy(structure_tensor(cd_omega(M)).astype(np.float32)).to(device)
class Cloze(nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        self.E = nn.Embedding(V, d); nn.init.normal_(self.E.weight, 0, 0.5)
        self.bias = nn.Parameter(torch.zeros(V))
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.w = nn.ParameterList([nn.Parameter(torch.randn(d,d,M)/np.sqrt(d*M))
                                   for _ in range(layers)])
    def forward(self, win, mL, mR):
        B = len(win)
        Q = torch.zeros(B, d, M, device=device)
        Q[:, :, 0:7] = self.E(win[:, :7]).permute(0,2,1) * mL.view(-1,1,1)
        Q[:, :, 8:15] = self.E(win[:, 8:]).permute(0,2,1) * mR.view(-1,1,1)
        for li, w in enumerate(self.w):
            Q = torch.einsum('ack,oia,bic->bok', T16, w, Q)
            if li < len(self.w)-1: Q = F.gelu(Q)
        return self.temp*(Q[:, :, 7] @ self.E.weight.T) + self.bias

need = not (os.path.exists('jp_bindL.npy') and os.path.exists('jp_kluni.npy'))
if need:
    n = int(0.9*len(ids))
    win = np.lib.stride_tricks.sliding_window_view(ids[:n], 15)
    win_t = torch.tensor(np.ascontiguousarray(win)).to(device)
    torch.manual_seed(0)
    m = Cloze().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
    for s in range(6000):
        ix = torch.randint(0, len(win_t), (4096,), device=device)
        w_ = win_t[ix]
        u = torch.rand(len(w_), device=device)
        mL = (u > 0.33).float(); mR = ((u < 0.33) | (u > 0.66)).float()
        loss = F.cross_entropy(m(w_, mL, mR), w_[:, 7])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    uni = np.bincount(ids, minlength=V).astype(np.float64)
    uni = torch.tensor(uni/uni.sum(), dtype=torch.float32, device=device).clamp_min(1e-9)
    lg_uni = torch.log(uni)
    winA = np.lib.stride_tricks.sliding_window_view(ids, 15)
    winA_t = torch.tensor(np.ascontiguousarray(winA)).to(device)
    N = len(winA_t)
    bindL_w = np.zeros(N); kluni_w = np.zeros(N)
    with torch.no_grad():
        for lo in range(0, N, 8192):
            w_ = winA_t[lo:lo+8192]
            one = torch.ones(len(w_), device=device); zero = torch.zeros(len(w_), device=device)
            lgB = F.log_softmax(m(w_, one, one), -1); pB = lgB.exp()
            lgR = F.log_softmax(m(w_, zero, one), -1)
            bindL_w[lo:lo+8192] = (pB*(lgB - lgR)).sum(-1).cpu().numpy()
            kluni_w[lo:lo+8192] = (pB*(lgB - lg_uni)).sum(-1).cpu().numpy()
    bindL = np.full(len(text), np.nan); bindL[np.arange(N)+7] = bindL_w
    kluni = np.full(len(text), np.nan); kluni[np.arange(N)+7] = kluni_w
    np.save('jp_bindL.npy', bindL); np.save('jp_kluni.npy', kluni)
else:
    bindL = np.load('jp_bindL.npy'); kluni = np.load('jp_kluni.npy')

# end-anchor score at char t: rank(bindL(t)) + rank(-kluni(t+1))
ok = ~np.isnan(bindL) & ~np.isnan(np.roll(kluni, -1))
ok[-8:] = False; ok[:8] = False
def rank(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r/len(x)
idx = np.flatnonzero(ok)
sc_end = np.full(len(text), -1e9)
sc_end[idx] = rank(bindL[idx]) + rank(-kluni[idx+1])

# census + oyaji check
thr = np.quantile(sc_end[idx], 1-0.10)
anch = sc_end > thr
cnt = Counter(text[t] for t in np.flatnonzero(anch))
print("後ろ切り錨TOP15:", ' '.join(f"{c if c!=chr(10) else '⏎'}×{k}"
      for c, k in cnt.most_common(15)))
# optional: check end-anchoring on given probe words (CLI args)
import sys
for probe in sys.argv[1:]:
    occ = [m.start() for m in re.finditer(re.escape(probe), text)]
    if not occ: continue
    n = len(probe)
    hit_end = sum(1 for s in occ if s+n <= len(text) and anch[s+n-1])   # cut at word end (correct)
    hit_mid = sum(1 for s in occ if n >= 2 and anch[s+n-2])     # cut one before end (wrong)
    print(f"{probe}×{len(occ)}: 末尾で切る(正) {hit_end} / 一つ手前で切る(誤) {hit_mid}")
mar = [m.start() for m in re.finditer('。', text)]
print(f"。×{len(mar)}: 。の直後で切る率 {np.mean([anch[s] for s in mar]):.1%}")

# boundary F1: end-anchor implies boundary at t+1
pred_b = np.zeros(len(text), bool)
pred_b[1:] = anch[:-1]
mask = np.zeros(len(text), bool); mask[16:len(text)-8] = True
def fstats(pred, tag):
    p_, t_ = pred[mask], gold[mask]
    tp=(p_&t_).sum(); fp=(p_&~t_).sum(); fn=(~p_&t_).sum()
    P,R = tp/max(tp+fp,1), tp/max(tp+fn,1)
    print(f"{tag:40s} | P {P:.3f} R {R:.3f} F1 {2*P*R/max(P+R,1e-9):.3f}", flush=True)
fstats(pred_b, "end-anchor(10%)由来の境界のみ")
CTX = 15
sur = np.load('jp_sur.npy'); ent = np.load('jp_ent.npy')
def rise(x):
    r = np.zeros(len(x)); r[1:] = x[1:]-x[:-1]; return r
sc = np.full(len(text), -1e9)
sc[CTX:CTX+len(sur)] = rise(sur)+rise(ent)
champ = sc > np.quantile(sc[sc>-1e8], 1-gold.mean())
fstats(champ, "champion")
fstats(champ | pred_b, "champion + end-anchor")
