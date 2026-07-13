#!/usr/bin/env python3
"""show_final.py — FINAL staged rendering with the distributional severance
meter (iso1+iso2) as tier-1 anchors (elite 10%), champion tiers below."""
import os, sys, re
from corpus import corpus_paths
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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

if os.path.exists('jp_disp.npy'):
    disp = np.load('jp_disp.npy')
else:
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
    d_ = np.zeros(N)
    with torch.no_grad():
        for lo in range(0, N, 8192):
            w_ = winA_t[lo:lo+8192]
            one = torch.ones(len(w_), device=device); zero = torch.zeros(len(w_), device=device)
            lgB = F.log_softmax(m(w_, one, one), -1); pB = lgB.exp()
            lgL = F.log_softmax(m(w_, one, zero), -1)
            lgR = F.log_softmax(m(w_, zero, one), -1)
            klu = (pB*(lgB - lg_uni)).sum(-1)
            kll = (pB*(lgB - lgR)).sum(-1)
            klr = (pB*(lgB - lgL)).sum(-1)
            d_[lo:lo+8192] = (-(kll+klr) - 0.5*klu).cpu().numpy()
    disp = np.full(len(text), -1e9)
    disp[np.arange(N)+7] = d_
    np.save('jp_disp.npy', disp)

CTX = 15
sur = np.load('jp_sur.npy'); ent = np.load('jp_ent.npy')
def rise(x):
    r = np.zeros(len(x)); r[1:] = x[1:]-x[:-1]; return r
sc = np.full(len(text), -1e9)
sc[CTX:CTX+len(sur)] = rise(sur)+rise(ent)

valid = disp > -1e8
anchor = valid & (disp > np.quantile(disp[valid], 1-0.10))   # elite 10%
t1 = np.zeros(len(text), bool); t1 |= anchor; t1[1:] |= anchor[:-1]
scv = sc[sc > -1e8]
t2 = (sc > np.quantile(scv, 1-0.30)) & ~t1
t3 = (sc > np.quantile(scv, 1-0.658)) & ~t1 & ~t2

def render(lo, hi, tiers):
    out = []
    for t in range(lo, hi):
        if 't1' in tiers and t1[t]: out.append('║')
        elif 't2' in tiers and t2[t]: out.append('│')
        elif 't3' in tiers and t3[t]: out.append('·')
        out.append(text[t] if text[t] != '\n' else '⏎')
    return ''.join(out)

for name, start in (("抜粋1", 400), ("抜粋2", min(4000, len(text)-300))):
    print(f"◆◆ {name} ◆◆")
    print("【第1段: 分布切断の錨(║)のみ】")
    print(render(start, start+200, {'t1'}))
    print("【第1+2段】")
    print(render(start, start+200, {'t1','t2'}))
    print("【全段】")
    print(render(start, start+200, {'t1','t2','t3'}))
    print()
