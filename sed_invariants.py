#!/usr/bin/env python3
"""sed_invariants.py — extract SEDENION-EXCLUSIVE parameters (not softmax stats):
  commutator  ||xy - yx||          (order sensitivity; also in quaternions)
  associator  ||(xy)z - x(yz)||    (bracket sensitivity; ZERO in quaternions -> sedenion-only)
  zerodiv     ||xy|| / (||x|| ||y||)   (annihilation; zero divisors are M>=16 only)
Char -> learned per-char sedenion (C channels x 16 comps) via a sedenion-product
next-char LM. Invariants computed over consecutive learned char-sedenions.
Test each as a boundary score + as an addition to the F1 0.822 equation."""
import os, sys, re, time
from corpus import corpus_paths
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import fugashi

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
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
chars = sorted(set(text)); V = len(chars)
stoi = {c:i for i,c in enumerate(chars)}
ids = np.array([stoi[c] for c in text])

tagger = fugashi.Tagger()
gold = np.zeros(L, bool); pos = 0
for line in text.split('\n'):
    p = pos
    for w in tagger(line):
        s = line.find(w.surface, p-pos)
        if s < 0: continue
        gold[pos+s] = True; p = pos+s+len(w.surface)
    pos += len(line)+1

M, C, CTX = 16, 8, 8
T = torch.from_numpy(structure_tensor(cd_omega(M)).astype(np.float32)).to(device)
def mul(x, y):   # (...,C,16) x (...,C,16) -> (...,C,16)
    return torch.einsum('ack,...pa,...pc->...pk', T, x, y)

class SedEmb(nn.Module):
    """context of CTX chars, each -> C sedenions; combine by left-fold product; readout."""
    def __init__(self):
        super().__init__()
        self.E = nn.Parameter(torch.randn(V, C, M)*0.3)
        self.pos = nn.Parameter(torch.randn(CTX, C, M)*0.1)   # position rotors
        self.out = nn.Linear(C*M, V)
    def emb(self, ctx):                       # (B,CTX) -> (B,CTX,C,16)
        return self.E[ctx]
    def forward(self, ctx):
        e = self.emb(ctx) + self.pos          # (B,CTX,C,16)
        acc = e[:, 0]
        for t in range(1, CTX):
            acc = mul(acc, e[:, t])
        return self.out(acc.reshape(len(ctx), C*M))

n = int(0.9*len(ids))
win = np.lib.stride_tricks.sliding_window_view(ids[:n], CTX+1)
win_t = torch.tensor(np.ascontiguousarray(win)).to(device)
torch.manual_seed(0)
m = SedEmb().to(device)
opt = torch.optim.Adam(m.parameters(), lr=3e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 5000)
t0 = time.time()
for s in range(5000):
    ix = torch.randint(0, len(win_t), (4096,), device=device)
    w_ = win_t[ix]
    loss = F.cross_entropy(m(w_[:, :CTX]), w_[:, CTX])
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if s % 1000 == 0: print(f"step {s} loss {loss.item():.3f}", flush=True)
print(f"trained {time.time()-t0:.0f}s", flush=True)

# ---- learned per-char sedenions (no position rotor: pure char identity)
with torch.no_grad():
    E = m.E.detach()                          # (V,C,16)
    e_all = E[torch.tensor(ids).to(device)]   # (L,C,16)
    nrm = e_all.pow(2).sum(-1).sqrt()         # (L,C)
    # bigram invariants at t (between char t and t+1)
    x, y = e_all[:-1], e_all[1:]
    xy = mul(x, y); yx = mul(y, x)
    com = (xy - yx).pow(2).sum((-1, -2)).sqrt().cpu().numpy()          # len L-1 at t
    zd  = (xy.pow(2).sum(-1).sqrt() /
           (nrm[:-1]*nrm[1:] + 1e-9)).mean(-1).cpu().numpy()           # len L-1 at t
    # trigram associator at t (chars t-1,t,t+1)
    a, b, c = e_all[:-2], e_all[1:-1], e_all[2:]
    aso = (mul(mul(a, b), c) - mul(a, mul(b, c))).pow(2).sum((-1, -2)).sqrt().cpu().numpy()  # len L-2 at t (offset+1)

def toL(arr, off):
    r = np.full(L, np.nan); r[off:off+len(arr)] = arr; return r
com_ = toL(com, 0); zd_ = toL(zd, 0); aso_ = toL(aso, 1)

# ---- evaluation
disp = np.load('jp_disp.npy'); disp = np.where(disp > -1e8, disp, np.nan)
kluni = np.load('jp_kluni.npy')
s0 = np.load('jp_sur.npy'); e0 = np.load('jp_ent.npy')
sur = toL(s0, 15); ent = toL(e0, 15)
def shl(x, k):
    r = np.full(L, np.nan); r[:-k] = x[k:]; return r
def rise(x):
    r = np.full(L, np.nan); r[1:] = x[1:]-x[:-1]; return r
klu1 = shl(kluni, 1); rs, re_ = rise(sur), rise(ent)

ok = np.ones(L, bool)
for a_ in (com_, zd_, aso_, disp, klu1, rs, re_): ok &= ~np.isnan(a_)
ok[:300] = False; ok[-16:] = False
idx = np.flatnonzero(ok); truth = gold[idx]; rate = truth.mean()
print(f"\ncommon {len(idx)}, gold rate {rate:.3f}", flush=True)
def rk(x):
    v = x[idx]; r = np.empty(len(v)); r[np.argsort(v)] = np.arange(len(v)); return r/len(v)
def f1(score):
    thr = np.quantile(score, 1-rate); pred = score > thr
    tp=(pred&truth).sum(); fp=(pred&~truth).sum(); fn=(~pred&truth).sum()
    P,R = tp/max(tp+fp,1), tp/max(tp+fn,1)
    return 2*P*R/max(P+R,1e-9)
def corr(x):
    v = x[idx]; return np.corrcoef(v, truth.astype(float))[0,1]

print("\n=== セデニオン固有パラメータ単体(両極性) ===")
for nm, a_ in (('commutator 交換子', com_), ('associator 結合子(セ固有)', aso_),
               ('zerodiv 消滅率(セ固有)', zd_)):
    print(f"{nm:26s} | 正 F1 {f1(rk(a_)):.4f} 逆 F1 {f1(-rk(a_)):.4f} | r={corr(a_):+.3f}", flush=True)

base = rk(rs)+rk(re_)+rk(disp)+rk(klu1)
print(f"\n方程式(4項) baseline          | F1 {f1(base):.4f}", flush=True)
print("=== 方程式に1項追加(符号は相関で選択) ===")
for nm, a_ in (('+commutator', com_), ('+associator', aso_), ('+zerodiv', zd_)):
    sgn = np.sign(corr(a_)) or 1.0
    print(f"{nm:26s} | F1 {f1(base + sgn*rk(a_)):.4f}", flush=True)
# all three
sg = {k: (np.sign(corr(v)) or 1.0) for k,v in (('c',com_),('a',aso_),('z',zd_))}
print(f"{'+全3項':26s} | F1 {f1(base + sg['c']*rk(com_)+sg['a']*rk(aso_)+sg['z']*rk(zd_)):.4f}", flush=True)
np.save('jp_com.npy', com_); np.save('jp_aso.npy', aso_); np.save('jp_zd.npy', zd_)
print("saved jp_com/aso/zd.npy", flush=True)
