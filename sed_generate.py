#!/usr/bin/env python3
"""sed_generate.py — retrain the gated sedenion RNN, then GENERATE text
autoregressively. Emit the carry gate during generation and insert boundaries
where the state resets => generation + unsupervised segmentation in one pass."""
import os, sys, re, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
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
chars = sorted(set(text)); V = len(chars)
stoi = {c:i for i,c in enumerate(chars)}; itos = {i:c for c,i in stoi.items()}
ids = np.array([stoi[c] for c in text], dtype=np.int64)

M, C = 16, 8
T = torch.from_numpy(structure_tensor(cd_omega(M)).astype(np.float32)).to(device)
def mul(x, y): return torch.einsum('ack,bpa,bpc->bpk', T, x, y)
class SedRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.R = nn.Parameter(torch.randn(V, C, M)*0.3)
        self.X = nn.Parameter(torch.randn(V, C, M)*0.3)
        self.gate = nn.Linear(2*C*M, C)
        self.out = nn.Linear(C*M, V)
    def step(self, s, c):
        r = self.R[c]; r = r/(r.pow(2).sum(-1, keepdim=True).sqrt()+1e-6)
        cand = mul(s, r); x = self.X[c]
        g = torch.sigmoid(self.gate(torch.cat([s.reshape(len(c),-1),
                                               cand.reshape(len(c),-1)], -1)))
        s2 = g[:, :, None]*cand + (1-g[:, :, None])*x
        s2 = s2/(s2.pow(2).sum(-1, keepdim=True).sqrt()+1e-6)
        return s2, g
    def forward(self, seq):
        B, Tl = seq.shape; s = torch.zeros(B, C, M, device=device)
        logits = []
        for t in range(Tl):
            s, _ = self.step(s, seq[:, t]); logits.append(self.out(s.reshape(B,-1)))
        return torch.stack(logits, 1)

m = SedRNN().to(device)
Tl, B = 64, 256; n = int(0.9*len(ids))
opt = torch.optim.Adam(m.parameters(), lr=2e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
idsT = torch.tensor(ids).to(device); t0 = time.time()
for s in range(4000):
    st = torch.randint(0, n-Tl-1, (B,), device=device)
    seq = idsT[(st[:, None]+torch.arange(Tl+1, device=device)[None, :])]
    lg = m(seq[:, :Tl])
    loss = F.cross_entropy(lg.reshape(B*Tl, V), seq[:, 1:Tl+1].reshape(-1))
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
    if s % 1000 == 0: print(f"step {s} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
torch.save(m.state_dict(), 'sedrnn.pt')
print(f"trained {time.time()-t0:.0f}s, saved sedrnn.pt", flush=True)

# ---- generation with carry-gate boundary insertion
@torch.no_grad()
def generate(seed, ngen=260, temp=1.0, gate_pct=35):
    m.eval()
    s = torch.zeros(1, C, M, device=device)
    gates = []
    for c in seed[:-1]:                        # warm up state on seed
        s, g = m.step(s, torch.tensor([stoi[c]], device=device))
    cur = seed[-1]; out = list(seed); glog = []
    for _ in range(ngen):
        s, g = m.step(s, torch.tensor([stoi[cur]], device=device))
        glog.append(g.mean().item())
        logits = m.out(s.reshape(1, -1)).squeeze(0)/temp
        p = F.softmax(logits, -1)
        cur = itos[torch.multinomial(p, 1).item()]
        out.append(cur)
    # boundary where carry gate is low (state reset) -> insert before that char
    gl = np.array(glog)
    thr = np.percentile(gl, gate_pct)
    segd = [out[0]]
    for k in range(1, len(out)):
        if k-1 < len(gl) and gl[k-1] < thr: segd.append('▁')
        segd.append(out[k])
    return ''.join(out), ''.join(segd)

print("\n" + "="*60)
for temp in (0.6, 0.8, 1.0):
    raw, seg = generate('　', ngen=240, temp=temp)
    print(f"\n--- 温度 {temp} (生 text) ---\n{raw}")
    print(f"--- 温度 {temp} + キャリーゲート区切り ---\n{seg}")
import sys
for seed in (sys.argv[1:] or [text[400:403], text[4000:4003]]):
    print(f"\n--- 種『{seed}』温度0.7 ---")
    print(generate(seed, ngen=200, temp=0.7)[1])
