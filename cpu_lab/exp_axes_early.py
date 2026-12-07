"""Non-circular version: find the axes EARLY, then train only along them.
 Phase 1: normal AdamW (full backprop) for T steps, recording theta every 5 steps.
 Phase 2: PCA of that early path -> top k directions V; continue from theta_T training only z (theta = theta_T + V z)
          (a) gradient = V^T (backprop gradient)          -> same backprop cost, k-number optimizer state
          (b) forward-only: one-sided finite differences along each axis (k+1 forward passes, NO backward pass)
 Report accuracy every 50 steps, steps to 90%, and compute units (forward = 1, backward = 2)."""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M
from exp_axes import unflat, AdamVec, fixed

def loss_only(P, b):
    logits, _ = M.forward(P, b[0]); return M.ce_loss(logits, b[1], b[2])[0]

def run(T, k, mode, seed=901, steps=600, lr_sub=0.05, eps=1e-3):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3)
    th0 = lab.flat(P); path = []; cost = 0; curve = []; hit = None
    for s in range(T):
        _, G = lab.grad(P, lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)])); cost += 3
        o.step(P, G, M.lr_schedule(s, steps, 50))
        if s % 5 == 4: path.append(lab.flat(P) - th0)
    thT = lab.flat(P); X = np.array(path); X = X - X.mean(0)
    V = np.linalg.svd(X, full_matrices=False)[2][:k].T
    z = np.zeros(k); ov = AdamVec(k, lr_sub)
    for s in range(T, steps):
        b = lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)])
        th = thT + V @ z
        if mode == "backprop":
            _, G = lab.grad(unflat(th), b); g = V.T @ lab.flat(G); cost += 3
        else:
            L0 = loss_only(unflat(th), b); g = np.array([(loss_only(unflat(th + eps * V[:, j]), b) - L0) / eps for j in range(k)]); cost += k + 1
        n = np.linalg.norm(g); g = g * min(1, 1 / (n + 1e-12))
        ov.step(z, g, M.lr_schedule(s, steps, 50))
        if (s + 1) % 50 == 0:
            a = lab.accuracy(unflat(thT + V @ z)); curve.append((s + 1, a))
            if a >= 0.9 and hit is None: hit = s + 1
    return {"hit": hit, "curve": curve, "final_loss": round(loss_only(unflat(thT + V @ z), fixed), 4), "cost_units": cost}

def job(a): return a, run(*a)

if __name__ == "__main__":
    jobs = [(T, k, m) for T in (50, 100, 150) for k in (2, 5) for m in ("backprop", "forward-only")]
    with Pool(2) as p: res = p.map(job, jobs)
    for a, r in res: print(a, r["hit"], r["curve"][-1], r["final_loss"], r["cost_units"], flush=True)
    json.dump([[list(a), r] for a, r in res], open("exp_axes_early.json", "w"))
