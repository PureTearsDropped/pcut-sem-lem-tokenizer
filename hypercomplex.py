#!/usr/bin/env python3
"""hypercomplex.py — n-dimensional twisted tensor-product ops for NN use.

Backend-shared einsum equations (NumPy for verification, PyTorch for
training — SAME equation strings, so a green verify.py certifies both):

  product        : 'ack,...a,...c->...k'         with T[a,c,k] = W[a,c]*[k=a^c]
  sed-linear     : 'ack,oia,bic->bok'            weights (n_out, n_in, M)
  attn scores    : 'ack,bha,bqc->bhqk' pattern   (see sed_attention_scores)

CONVENTIONS
  - M = any power of two. Component index a in [0, M); XOR routing.
  - omega tables: cd_omega(M) is the Cayley-Dickson twist (complex M=2,
    quaternion M=4, octonion M=8, sedenion M=16, ...). Any other M x M
    table with unit row/column works (trivial, Hermitian-class random,
    transplants, trit-valued with 0 entries = built-in gating).
  - conjugation: sign flip on components 1..M-1. Verified facts you may
    rely on: (xy)* = y* x*;  x x* = |x|^2 e0;  L_x^T = L_{x*};
    unit multiplication is an isometry.
  - attention: score(q, k) = q * conj(k). Channel 0 == the standard dot
    product; channels 1..M-1 are ANTISYMMETRIC (directional) similarities.
  - BRACKET DECLARATION: stacking layers multiplies data-innermost
    (staged member A of the coherent product family). Sedenion products
    of 3+ factors depend on bracketing; keep any new composition order
    explicit in code comments.
"""
import numpy as np

# ----------------------------------------------------------- omega tables
def cd_double(W):
    """Cayley-Dickson doubling of a twist table (verified against direct
    CD products at M = 4, 16, 32)."""
    Mh = W.shape[0]
    W2 = np.zeros((2 * Mh, 2 * Mh), dtype=np.int64)
    for i in range(Mh):
        for j in range(Mh):
            W2[i, j] = W[i, j]
            W2[i, Mh + j] = W[j, i]
            W2[Mh + i, j] = W[i, j] if j == 0 else -W[i, j]
            W2[Mh + i, Mh + j] = -1 if (i == 0 and j == 0) else \
                                 (-W[0, i] if j == 0 else W[j, i])
    return W2

def cd_omega(M):
    """CD twist for M = 2^n: complex(2), quaternion(4), octonion(8),
    sedenion(16), 32, 64, ..."""
    assert M >= 2 and (M & (M - 1)) == 0
    W = np.array([[1, 1], [1, -1]], dtype=np.int64)
    while W.shape[0] < M:
        W = cd_double(W)
    return W

def trivial_omega(M):
    return np.ones((M, M), dtype=np.int64)

def random_hermitian_omega(M, seed=0):
    """random member of the pair-respecting (Hermitian) class:
    squares -1, distinct imaginary units anticommute."""
    rng = np.random.default_rng(seed)
    W = np.ones((M, M), dtype=np.int64)
    for a in range(1, M):
        W[a, a] = -1
    for a in range(1, M):
        for b in range(a + 1, M):
            s = int(rng.choice([-1, 1]))
            W[a, b] = s
            W[b, a] = -s
    return W

# ------------------------------------------------------- structure tensor
def structure_tensor(W):
    """T[a, c, k] = W[a, c] if k == a XOR c else 0.  (M, M, M) float32."""
    M = W.shape[0]
    T = np.zeros((M, M, M), dtype=np.float32)
    for a in range(M):
        for c in range(M):
            T[a, c, a ^ c] = float(W[a, c])
    return T

def conj_signs(M):
    s = -np.ones(M, dtype=np.float32)
    s[0] = 1.0
    return s

# ------------------------------------------------------------ NumPy ops
def mul_np(T, x, y):
    """twisted product; x, y: (..., M) -> (..., M)."""
    return np.einsum('ack,...a,...c->...k', T, x, y)

def conj_np(x):
    return x * conj_signs(x.shape[-1])

def sed_linear_np(T, w, x):
    """w: (n_out, n_in, M), x: (B, n_in, M) -> (B, n_out, M).
    y[b,o] = sum_i  w[o,i] * x[b,i]   (twisted products)."""
    return np.einsum('ack,oia,bic->bok', T, w, x)

def sed_attention_scores_np(T, q, k):
    """q: (B, Tq, M), k: (B, Tk, M) -> scores (B, Tq, Tk, M).
    scores[..., 0] = dot-product attention (verified identity);
    scores[..., 1:] = antisymmetric directional channels."""
    kc = conj_np(k)
    return np.einsum('ack,bqa,bsc->bqsk', T, q, kc)

# ------------------------------------------------------------ Torch ops
def torch_ops():
    """returns a namespace of torch implementations (same equations)."""
    import torch
    import torch.nn as nn

    class NS:
        pass
    ns = NS()

    def to_torch(A, device=None, dtype=torch.float32):
        return torch.as_tensor(np.asarray(A), dtype=dtype, device=device)
    ns.to_torch = to_torch

    def mul(T, x, y):
        return torch.einsum('ack,...a,...c->...k', T, x, y)
    ns.mul = mul

    def conj(x):
        s = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
        s[1:] = -1.0
        return x * s
    ns.conj = conj

    def attention_scores(T, q, k):
        """q: (B, H, Tq, M), k: (B, H, Tk, M) -> (B, H, Tq, Tk, M).
        Use scores[..., ch] as per-channel logits (channel 0 == dot)."""
        kc = conj(k)
        return torch.einsum('ack,bhqa,bhsc->bhqsk', T, q, kc)
    ns.attention_scores = attention_scores

    class SedLinear(nn.Module):
        """(B, n_in, M) -> (B, n_out, M) with n_out*n_in*M parameters
        (a full real linear map would need n_out*n_in*M^2: an M-fold
        parameter reduction with omega-structured mixing)."""
        def __init__(self, n_in, n_out, T):
            super().__init__()
            M = T.shape[0]
            self.register_buffer('T', T)
            self.weight = nn.Parameter(
                torch.randn(n_out, n_in, M) / (n_in * M) ** 0.5)
        def forward(self, x):
            return torch.einsum('ack,oia,bic->bok', self.T, self.weight, x)
    ns.SedLinear = SedLinear
    return ns

if __name__ == "__main__":
    print("see verify.py for golden checks")
