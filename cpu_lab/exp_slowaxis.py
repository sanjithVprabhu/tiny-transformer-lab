"""Follow-ups from the butterfly tracking (the important axis has a tiny but steady force, buried under bigger,
oscillating forces):
 amplify : boost the slow, consistent part of the gradient online, without knowing the axis:
           g' = g + lam * EMA_alpha(g)  (the 'Grokfast' filter idea), then AdamW. lam in {1, 3, 5}, alpha 0.98. Seeds 200-207.
 fwd     : forward-only training along the 2 known axes (one-sided finite differences, 3 forward passes per step,
           no backward pass) vs backprop projected onto the same axes. Seeds 0, 1."""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M
from exp_axes import unflat, AdamVec, fixed

def amp(a):
    lam, seed = a; rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3)
    ema = {k: np.zeros_like(v) for k, v in P.items()}
    for s in range(600):
        _, G = lab.grad(P, lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]))
        for k in G: ema[k] = 0.98 * ema[k] + 0.02 * G[k]; G[k] = G[k] + lam * ema[k]
        o.step(P, G, M.lr_schedule(s, 600, 50))
        if (s + 1) % 25 == 0 and lab.accuracy(P) >= 0.9: return a, s + 1
    return a, None

def fwd(a):
    mode, seed = a; V2 = np.load("axes_pca.npy")[:2].T; th0 = lab.flat(lab.load("1_pretrained"))
    rng = np.random.default_rng(seed); z = np.zeros(2); o = AdamVec(2, 0.05); curve = []; passes = 0
    for s in range(600):
        b = lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]); th = th0 + V2 @ z
        if mode == "backprop":
            _, G = lab.grad(unflat(th), b); g = V2.T @ lab.flat(G); passes += 3
        else:
            f = lambda v: M.ce_loss(M.forward(unflat(v), b[0])[0], b[1], b[2])[0]
            L0 = f(th); g = np.array([(f(th + 1e-3 * V2[:, j]) - L0) / 1e-3 for j in range(2)]); passes += 3
        g = g * min(1, 1 / (np.linalg.norm(g) + 1e-12)); o.step(z, g, M.lr_schedule(s, 600, 50))
        if (s + 1) % 50 == 0: curve.append((s + 1, lab.accuracy(unflat(th0 + V2 @ z))))
    return a, {"curve": curve, "forward-pass equivalents": passes}

if __name__ == "__main__":
    with Pool(2) as p:
        r1 = p.map(fwd, [(m, s) for m in ("backprop", "forward-only") for s in (0, 1)])
        r2 = p.map(amp, [(lam, s) for lam in (1.0, 3.0, 5.0) for s in range(200, 208)])
    for a, r in r1: print(a, r, flush=True)
    out = {str(l): [h for (a, h) in r2 if a[0] == l] for l in (1.0, 3.0, 5.0)}; print(out, flush=True)
    json.dump({"fwd": [[list(a), r] for a, r in r1], "amplify": out}, open("exp_slowaxis.json", "w"))
