#!/usr/bin/env python3
"""sed_rnn_state.py — gated sedenion recurrent STATE machine.
Each char applies a learned rotor R[c] to a running sedenion state; a gate g_t
decides carry (mult running state) vs reset (fresh char embedding X[c]).
Trained only to predict the next char. We then read out g_t (carry gate) and
the state velocity ||s_t - s_{t-1}|| and ask: do they mark boundaries?"""
import os, sys, re, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import fugashi
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
from corpus import corpus_paths
from hypercomplex import cd_omega, structure_tensor
device = 'cuda'
torch.manual_seed(0)  # 再現性: jp_carry を決定的に（他の生成器と統一）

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

M, C = 16, 8
T = torch.from_numpy(structure_tensor(cd_omega(M)).astype(np.float32)).to(device)
def mul(x, y):  # (B,C,16)
    return torch.einsum('ack,bpa,bpc->bpk', T, x, y)

class SedRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.R = nn.Parameter(torch.randn(V, C, M)*0.3)   # per-char rotor
        self.X = nn.Parameter(torch.randn(V, C, M)*0.3)   # per-char fresh state
        self.gate = nn.Linear(2*C*M, C)                   # carry gate per channel
        self.out = nn.Linear(C*M, V)
    def step(self, s, c):
        r = self.R[c]; r = r/(r.pow(2).sum(-1, keepdim=True).sqrt()+1e-6)
        cand = mul(s, r)
        x = self.X[c]
        g = torch.sigmoid(self.gate(torch.cat([s.reshape(len(c),-1),
                                               cand.reshape(len(c),-1)], -1)))
        s2 = g[:, :, None]*cand + (1-g[:, :, None])*x
        s2 = s2/(s2.pow(2).sum(-1, keepdim=True).sqrt()+1e-6)   # keep on sphere
        return s2, g
    def forward(self, seq):        # seq (B,Tlen) -> logits (B,Tlen,V), gates (B,Tlen,C)
        B, Tl = seq.shape
        s = torch.zeros(B, C, M, device=device)
        logits, gates = [], []
        for t in range(Tl):
            s, g = self.step(s, seq[:, t])
            logits.append(self.out(s.reshape(B, -1))); gates.append(g)
        return torch.stack(logits, 1), torch.stack(gates, 1)

# quick shape/finite check
m = SedRNN().to(device)
_lg, _g = m(torch.tensor(ids[:20]).to(device)[None])
assert _lg.shape == (1, 20, V) and torch.isfinite(_lg).all(), "forward bad"
print("forward check OK", flush=True)

# ---- train on random contiguous segments (truncated BPTT)
Tl = 64; B = 256
n = int(0.9*L)
opt = torch.optim.Adam(m.parameters(), lr=2e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
idsT = torch.tensor(ids).to(device)
t0 = time.time()
for s in range(4000):
    st = torch.randint(0, n-Tl-1, (B,), device=device)
    seq = idsT[(st[:, None]+torch.arange(Tl+1, device=device)[None, :])]
    lg, _ = m(seq[:, :Tl])
    loss = F.cross_entropy(lg.reshape(B*Tl, V), seq[:, 1:Tl+1].reshape(-1))
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(); sch.step()
    if s % 800 == 0: print(f"step {s} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
print(f"trained {time.time()-t0:.0f}s", flush=True)

# ---- extract over full corpus as S contiguous parallel streams (state continuity)
S = 200
cut = (L//S)*S
streams = idsT[:cut].reshape(S, -1)          # (S, Lseg)
Lseg = streams.shape[1]
gate_seq = np.zeros((S, Lseg)); vel_seq = np.zeros((S, Lseg))
m.eval()
with torch.no_grad():
    st = torch.zeros(S, C, M, device=device)
    prev = st
    for t in range(Lseg):
        st, g = m.step(st, streams[:, t])
        gate_seq[:, t] = g.mean(-1).cpu().numpy()
        vel_seq[:, t] = (st-prev).pow(2).sum((-1,-2)).sqrt().cpu().numpy()
        prev = st
# unfold back to linear positions
carry = np.full(L, np.nan); vel = np.full(L, np.nan)
carry[:cut] = gate_seq.reshape(-1); vel[:cut] = vel_seq.reshape(-1)
np.save('jp_carry.npy', carry); np.save('jp_vel.npy', vel)

# ---- evaluate: does low carry gate / high velocity mark boundaries?
def rise(x):
    r = np.full(L, np.nan); r[1:] = x[1:]-x[:-1]; return r
ok = ~np.isnan(carry) & ~np.isnan(vel)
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
for nm, a_ in (('carry gate g', carry), ('1-carry (reset)', -carry),
               ('state velocity', vel), ('velocity RISE', rise(vel)),
               ('carry DROP (-rise g)', -rise(carry))):
    print(f"{nm:22s} | F1 {f1(rk(a_)):.4f} | r={corr(a_):+.3f}", flush=True)
print("saved jp_carry.npy jp_vel.npy", flush=True)
