#!/usr/bin/env python3
"""jp_distribution.py — use the DISTRIBUTION of predictability, not just the
realized surprisal. Signals: entropy H (level/rise), top1, margin,
JS divergence between consecutive predictive distributions (belief shift).
Japanese, gold = unidic. Champion to beat: surprisal-rise F1 0.801."""
import os, sys, re
from corpus import corpus_paths
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import fugashi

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
rate = gold.mean()

M, CTX, d = 16, 15, 32
T16 = torch.from_numpy(structure_tensor(cd_omega(M)).astype(np.float32)).to(device)
class SedChunk(nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        self.E = nn.Embedding(V, d); nn.init.normal_(self.E.weight, 0, 0.5)
        self.bias = nn.Parameter(torch.zeros(V))
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.w = nn.ParameterList([nn.Parameter(torch.randn(d,d,M)/np.sqrt(d*M))
                                   for _ in range(layers)])
    def forward(self, ctx):
        B = len(ctx)
        Q = torch.zeros(B, d, M, device=device)
        Q[:, :, :CTX] = self.E(ctx).permute(0, 2, 1)
        for li, w in enumerate(self.w):
            Q = torch.einsum('ack,oia,bic->bok', T16, w, Q)
            if li < len(self.w)-1: Q = F.gelu(Q)
        return self.temp*(Q[:, :, M-1] @ self.E.weight.T) + self.bias

n = int(0.9*len(ids))
win = np.lib.stride_tricks.sliding_window_view(ids[:n], CTX+1)
win_t = torch.tensor(np.ascontiguousarray(win)).to(device)
torch.manual_seed(0)
m = SedChunk().to(device)
opt = torch.optim.Adam(m.parameters(), lr=3e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
for s in range(6000):
    ix = torch.randint(0, len(win_t), (4096,), device=device)
    w_ = win_t[ix]
    loss = F.cross_entropy(m(w_[:, :CTX]), w_[:, CTX])
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
print("LM trained.", flush=True)

winA = np.lib.stride_tricks.sliding_window_view(ids, CTX+1)
winA_t = torch.tensor(np.ascontiguousarray(winA)).to(device)
N = len(winA_t)
sur = np.zeros(N); ent = np.zeros(N); top1 = np.zeros(N); marg = np.zeros(N)
js = np.zeros(N)   # JS(p_{t-1}, p_t), stored at t
prev_tail = None
bs = 16384
with torch.no_grad():
    for lo in range(0, N, bs):
        w_ = winA_t[lo:lo+bs]
        lg = m(w_[:, :CTX])
        p = F.softmax(lg, -1)
        lp = torch.log(p.clamp_min(1e-12))
        sur[lo:lo+bs] = (-lp[torch.arange(len(w_)), w_[:, CTX]]).cpu().numpy()
        ent[lo:lo+bs] = (-(p*lp).sum(-1)).cpu().numpy()
        t2 = torch.topk(p, 2, dim=-1).values
        top1[lo:lo+bs] = t2[:, 0].cpu().numpy()
        marg[lo:lo+bs] = (t2[:, 0]-t2[:, 1]).cpu().numpy()
        # JS between consecutive rows (within chunk; stitch with prev tail)
        pp = p if prev_tail is None else torch.cat([prev_tail, p], 0)
        a, b_ = pp[:-1], pp[1:]
        mm = 0.5*(a+b_)
        kl1 = (a*(torch.log(a.clamp_min(1e-12))-torch.log(mm.clamp_min(1e-12)))).sum(-1)
        kl2 = (b_*(torch.log(b_.clamp_min(1e-12))-torch.log(mm.clamp_min(1e-12)))).sum(-1)
        j = (0.5*(kl1+kl2)).cpu().numpy()
        s0 = lo if prev_tail is not None else lo+1
        js[s0:lo+len(w_)] = j[-(lo+len(w_)-s0):]
        prev_tail = p[-1:].clone()

truth = gold[CTX:CTX+N]
def stats(score, tag):
    thr = np.quantile(score, 1-rate); pred = score > thr
    tp=(pred&truth).sum(); fp=(pred&~truth).sum(); fn=(~pred&truth).sum()
    P,R = tp/max(tp+fp,1), tp/max(tp+fn,1)
    print(f"{tag:40s} | F1 {2*P*R/max(P+R,1e-9):.3f}", flush=True)
def rise(x):
    r = np.zeros(len(x)); r[1:] = x[1:]-x[:-1]; return r

print(f"gold rate {rate:.3f} | champion: surprisal-rise 0.801")
stats(sur, "surprisal level (0.744 recheck)")
stats(rise(sur), "surprisal RISE (0.801 recheck)")
stats(ent, "entropy level")
stats(rise(ent), "entropy RISE")
stats(-top1, "1 - top1 (flatness)")
stats(rise(-top1), "flatness RISE")
stats(-marg, "-margin")
stats(js, "JS(p_t-1, p_t)  belief shift")
stats(rise(js), "JS RISE")
stats(rise(sur)+rise(ent), "sur-rise + ent-rise")
stats(rise(sur)+3*js, "sur-rise + 3*JS")
stats(rise(ent)+3*js, "ent-rise + 3*JS")
np.save('jp_sur.npy', sur); np.save('jp_ent.npy', ent); np.save('jp_js.npy', js)
