#!/usr/bin/env python3
"""multi_horizon.py — 12 chars -> predict next 4 (12+4=16=one sedenion).
Fill sedenion components 0-11 with context, predict slots 12,13,14,15.
Each char p then gets predicted from 4 distances (p-1..p-4) => horizon profile.
Boundary = hard-to-predict from ALL distances. Test + fold into ensemble."""
import os, sys, re, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import fugashi
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
from corpus import corpus_paths
from hypercomplex import cd_omega, structure_tensor
device = 'cuda'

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
L = len(text)
chars = sorted(set(text)); V = len(chars); stoi = {c:i for i,c in enumerate(chars)}
ids = np.array([stoi[c] for c in text], dtype=np.int64)
tagger = fugashi.Tagger()
gold = np.zeros(L, bool); pos = 0
for line in text.split('\n'):
    p = pos
    for w in tagger(line):
        s = line.find(w.surface, p-pos)
        if s < 0: continue
        gold[pos+s] = True; p = pos+s+len(w.surface)
    pos += len(line)+1

M, CTX, H, d = 16, 12, 4, 32
T16 = torch.from_numpy(structure_tensor(cd_omega(M)).astype(np.float32)).to(device)
class Multi(nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        self.E = nn.Embedding(V, d); nn.init.normal_(self.E.weight, 0, 0.5)
        self.bias = nn.Parameter(torch.zeros(H, V))
        self.temp = nn.Parameter(torch.ones(H))
        self.w = nn.ParameterList([nn.Parameter(torch.randn(d,d,M)/np.sqrt(d*M))
                                   for _ in range(layers)])
    def forward(self, ctx):
        B = len(ctx)
        Q = torch.zeros(B, d, M, device=device)
        Q[:, :, :CTX] = self.E(ctx).permute(0, 2, 1)
        for li, w in enumerate(self.w):
            Q = torch.einsum('ack,oia,bic->bok', T16, w, Q)
            if li < len(self.w)-1: Q = F.gelu(Q)
        outs = []
        for h in range(H):                       # slots 12,13,14,15
            outs.append(self.temp[h]*(Q[:, :, CTX+h] @ self.E.weight.T) + self.bias[h])
        return outs

n = int(0.9*len(ids))
win = np.lib.stride_tricks.sliding_window_view(ids[:n], CTX+H)   # 12 ctx + 4 tgt
win_t = torch.tensor(np.ascontiguousarray(win)).to(device)
torch.manual_seed(0)
m = Multi().to(device)
opt = torch.optim.Adam(m.parameters(), lr=3e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
t0 = time.time()
for s in range(6000):
    ix = torch.randint(0, len(win_t), (4096,), device=device)
    w_ = win_t[ix]
    outs = m(w_[:, :CTX])
    loss = sum(F.cross_entropy(outs[h], w_[:, CTX+h]) for h in range(H))
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if s % 1500 == 0:
        ce = [F.cross_entropy(outs[h], w_[:, CTX+h]).item() for h in range(H)]
        print(f"step {s} CE/horizon {[round(c,2) for c in ce]} ({time.time()-t0:.0f}s)", flush=True)
print(f"trained {time.time()-t0:.0f}s", flush=True)

winA = np.lib.stride_tricks.sliding_window_view(ids, CTX+H)
winA_t = torch.tensor(np.ascontiguousarray(winA)).to(device)
N = len(winA_t)
# sur_h[j] = surprisal predicting the (CTX+h)-th char of window j
surH = np.zeros((H, N))
bs = 16384
with torch.no_grad():
    for lo in range(0, N, bs):
        w_ = winA_t[lo:lo+bs]; outs = m(w_[:, :CTX])
        for h in range(H):
            lp = F.log_softmax(outs[h], -1)
            surH[h, lo:lo+bs] = (-lp[torch.arange(len(w_), device=device),
                                     w_[:, CTX+h]]).cpu().numpy()
# align to predicted-char position p: window j starts at char j, predicts char j+CTX+h.
# so char p is predicted from horizon h when j = p-CTX-h.  hh[h] indexed by p.
hh = [np.full(L, np.nan) for _ in range(H)]
for h in range(H):
    p_start = CTX+h
    hh[h][p_start:p_start+N] = surH[h]            # value at char p = predicting p from dist (h+1)
# hh[0] = predict p from p-1 (nearest), hh[3] = from p-4 (farthest)
np.save('jp_h1.npy', hh[0]); np.save('jp_h2.npy', hh[1])
np.save('jp_h3.npy', hh[2]); np.save('jp_h4.npy', hh[3])

def rise(x):
    r = np.full(L, np.nan); r[1:] = x[1:]-x[:-1]; return r
hmean = np.nanmean(np.stack(hh), 0)
hfar = hh[3] - hh[0]                              # far minus near (horizon growth)
ok = np.ones(L, bool)
for a_ in hh: ok &= ~np.isnan(a_)
ok[:300] = False; ok[-16:] = False
idx = np.flatnonzero(ok); truth = gold[idx]; rate = truth.mean()
def rk(x):
    v = x[idx]; r = np.empty(len(v)); r[np.argsort(v)] = np.arange(len(v)); return r/len(v)
def f1(score):
    thr = np.quantile(score, 1-rate); pred = score > thr
    tp=(pred&truth).sum(); fp=(pred&~truth).sum(); fn=(~pred&truth).sum()
    P,R_=tp/max(tp+fp,1),tp/max(tp+fn,1); return 2*P*R_/max(P+R_,1e-9)
def corr(x): return np.corrcoef(x[idx], truth.astype(float))[0,1]
print(f"\ncommon {len(idx)} gold rate {rate:.3f}", flush=True)
for nm, a_ in (('h1 近(p-1)',hh[0]),('h2 (p-2)',hh[1]),('h3 (p-3)',hh[2]),
               ('h4 遠(p-4)',hh[3]),('地平線平均',hmean),('遠-近 growth',hfar),
               ('h1 RISE',rise(hh[0]))):
    print(f"{nm:16s} | F1 {f1(rk(a_)):.4f} | r={corr(a_):+.3f}", flush=True)
print("saved jp_h1..h4.npy", flush=True)
