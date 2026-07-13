#!/usr/bin/env python3
"""verify.py — golden checks for hypercomplex.py.

Run from the package root. NumPy checks always run (and certify the
einsum equations); Torch checks run if torch is installed and certify
the mirrored implementations.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'gates'))

from hypercomplex import (cd_omega, trivial_omega, random_hermitian_omega,
                          structure_tensor, mul_np, conj_np,
                          sed_linear_np, sed_attention_scores_np)

def main():
    rng = np.random.default_rng(0)
    fails = 0

    # 1) cd_omega matches the verified gate-level tables
    from sedenion_tensor_logic import OMEGA, ref_mult
    from quat_tensor_hardware import OM4
    ok = (np.array_equal(cd_omega(4), OM4)
          and np.array_equal(cd_omega(16), OMEGA))
    print("cd_omega == verified gate-level tables (M=4,16):", ok)
    fails += not ok

    # 2) einsum product == exact integer reference (sedenion)
    T16 = structure_tensor(cd_omega(16))
    ok = True
    for _ in range(20):
        x = rng.integers(-9, 10, 16).astype(np.float32)
        y = rng.integers(-9, 10, 16).astype(np.float32)
        ok &= np.allclose(mul_np(T16, x, y),
                          np.array(ref_mult(list(map(int, x)),
                                            list(map(int, y)))))
    print("einsum product == gate-level reference (20 tests):", ok)
    fails += not ok

    # 3) attention identities: ch0 = dot, ch1.. antisymmetric
    B, Tq, Tk, M = 2, 5, 7, 16
    q = rng.standard_normal((B, Tq, M)).astype(np.float32)
    k = rng.standard_normal((B, Tk, M)).astype(np.float32)
    S = sed_attention_scores_np(T16, q, k)
    dot = np.einsum('bqa,bsa->bqs', q, k)
    ok1 = np.allclose(S[..., 0], dot, atol=1e-4)
    S_rev = sed_attention_scores_np(T16, k, q)
    ok2 = np.allclose(S[..., 1:], -np.swapaxes(S_rev, 1, 2)[..., 1:], atol=1e-4)
    print("attention ch0 == dot product:", ok1,
          "| ch1..15 antisymmetric:", ok2)
    fails += not (ok1 and ok2)

    # 4) conj laws and isometry
    x = rng.standard_normal(16).astype(np.float32)
    y = rng.standard_normal(16).astype(np.float32)
    ok1 = np.allclose(conj_np(mul_np(T16, x, y)),
                      mul_np(T16, conj_np(y), conj_np(x)), atol=1e-4)
    n = mul_np(T16, x, conj_np(x))
    ok2 = np.isclose(n[0], x @ x, atol=1e-4) and np.allclose(n[1:], 0, atol=1e-4)
    u = np.zeros(16, dtype=np.float32); u[5] = 1
    ok3 = np.isclose(np.linalg.norm(mul_np(T16, u, x)), np.linalg.norm(x),
                     atol=1e-4)
    print("(xy)* = y*x*:", ok1, "| x x* = |x|^2 e0:", ok2,
          "| unit isometry:", ok3)
    fails += not (ok1 and ok2 and ok3)

    # 5) sed_linear equation == loop of products
    n_in, n_out = 3, 4
    w = rng.standard_normal((n_out, n_in, M)).astype(np.float32)
    xb = rng.standard_normal((B, n_in, M)).astype(np.float32)
    Y = sed_linear_np(T16, w, xb)
    Yref = np.zeros_like(Y)
    for b in range(B):
        for o in range(n_out):
            for i in range(n_in):
                Yref[b, o] += mul_np(T16, w[o, i], xb[b, i])
    ok = np.allclose(Y, Yref, atol=1e-4)
    print("sed_linear einsum == explicit product loop:", ok)
    fails += not ok

    # 6) other omegas run through the same machinery
    for name, W in (("trivial", trivial_omega(16)),
                    ("hermitian-random", random_hermitian_omega(16)),
                    ("octonion", cd_omega(8)), ("M=32", cd_omega(32))):
        T = structure_tensor(W)
        Mw = W.shape[0]
        a = rng.standard_normal(Mw).astype(np.float32)
        b = rng.standard_normal(Mw).astype(np.float32)
        r = mul_np(T, a, b)
        ref = np.zeros(Mw)
        for i in range(Mw):
            for j in range(Mw):
                ref[i ^ j] += W[i, j] * a[i] * b[j]
        okw = np.allclose(r, ref, atol=1e-3)
        print(f"omega plug-in [{name}]:", okw)
        fails += not okw

    # 7) torch mirrors (if available)
    try:
        import torch
        from hypercomplex import torch_ops
        tt = torch_ops()
        Tt = tt.to_torch(T16)
        xq = tt.to_torch(q).unsqueeze(1)            # (B, 1 head, Tq, M)
        xk = tt.to_torch(k).unsqueeze(1)
        St = tt.attention_scores(Tt, xq, xk).squeeze(1).numpy()
        ok = np.allclose(St, S, atol=1e-4)
        lin = tt.SedLinear(n_in, n_out, Tt)
        with torch.no_grad():
            lin.weight.copy_(tt.to_torch(w))
        Yt = lin(tt.to_torch(xb)).detach().numpy()
        ok &= np.allclose(Yt, Y, atol=1e-4)
        g = tt.SedLinear(n_in, n_out, Tt)(tt.to_torch(xb)).sum()
        g.backward()
        print("torch mirrors == numpy, gradients flow:", bool(ok))
        fails += not ok
    except ImportError:
        print("torch not installed here: torch checks will run on the "
              "training machine (equations already certified via numpy).")

    print("ALL GREEN" if fails == 0 else f"{fails} CHECK(S) FAILED")
    return fails

if __name__ == "__main__":
    raise SystemExit(main())
