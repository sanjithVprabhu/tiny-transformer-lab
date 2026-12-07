"""Correctness checks for model.py: finite-difference gradients and KV-cache generation."""
import numpy as np
import model as M

cfg = dict(D=8, n_layers=2, n_heads=2, H=16, rope_base=10000.0, eps=1e-6, max_len=40)
V = 7
rng = np.random.default_rng(1)
P = M.init_params(V, cfg, seed=3)
ids = rng.integers(0, V, (2, 5))
tgt = rng.integers(0, V, (2, 5))
w = (rng.random((2, 5)) > 0.3).astype(float) * rng.normal(1, 0.5, (2, 5))   # mixed-sign weights
Pref = M.init_params(V, cfg, seed=9)
_, cref = M.forward(Pref, ids, cfg)
mask = (rng.random((2, 5)) > 0.2).astype(float)


def total_loss(P):
    logits, c = M.forward(P, ids, cfg)
    l1, d1, _ = M.ce_loss(logits, tgt, w)
    l2, d2 = M.kl_to_ref(logits, cref["logits"], mask)
    return l1 + 0.3 * l2, d1 + 0.3 * d2, c


loss, dlog, c = total_loss(P)
G, _ = M.backward(P, c, dlog, cfg)
worst = 0.0
for name, W in P.items():
    num = np.zeros_like(W)
    for i in np.ndindex(W.shape):
        old = W[i]
        W[i] = old + 1e-6; lp = total_loss(P)[0]
        W[i] = old - 1e-6; lm = total_loss(P)[0]
        W[i] = old
        num[i] = (lp - lm) / 2e-6
    err = np.max(np.abs(num - G[name])) / (np.max(np.abs(num)) + np.max(np.abs(G[name])) + 1e-12)
    worst = max(worst, err)
    print(f"{name:7s} rel err {err:.2e}")
print("WORST gradient relative error:", worst)
assert worst < 1e-6

# KV-cache generation must reproduce the full forward pass exactly
seq = rng.integers(3, V, (3, 9))
full, _ = M.forward(P, seq, cfg)
kv = [[None, None] for _ in range(cfg["n_layers"])]
step_logits = np.stack([M.step(P, seq[:, t], t, kv, cfg) for t in range(seq.shape[1])], 1)
diff = np.max(np.abs(full - step_logits))
print("KV cache vs full forward, max difference:", diff)
assert diff < 1e-10
print("ALL CHECKS PASSED")
