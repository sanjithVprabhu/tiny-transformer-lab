"""Can the small linear system fitted to the early path forecast where the weights will be, so training can jump ahead?
From the recorded paths: at step t0, fit z_{s+1} = A z_s + c on the top-8 directions of the path so far, run it n windows
ahead, and compare (accuracy, distance to the true future point) with: the real weights at t0, a straight-line (velocity)
forecast, and the real weights at t0+n. Then continue training from each (fresh AdamW, lr 2e-3 constant) and count steps to 90%."""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M
from an_weights import unflat

EVERY = 5
def fit(traj, upto, k=8, win=None):
    X = traj[(0 if win is None else max(0, upto - win)):upto + 1].astype(np.float64); mu = X[-1]
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False); B = Vt[:k]; Z = (X - mu) @ B.T
    coef, *_ = np.linalg.lstsq(np.c_[Z[:-1], np.ones(len(Z) - 1)], Z[1:], rcond=None); return mu, B, coef[:k].T, coef[k], Z[-1]

def forecast(traj, upto, n, win=None):
    mu, B, A, c, z = fit(traj, upto, win=win)
    for _ in range(n): z = A @ z + c
    return mu + z @ B

def cont(P, seed, steps=400):
    rng = np.random.default_rng(seed); o = M.AdamW(P, 2e-3)
    for s in range(steps):
        b = lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]); lo, c = M.forward(P, b[0])
        _, dl, _ = M.ce_loss(lo, b[1], b[2]); G, _ = M.backward(P, c, dl); o.step(P, G, min(1.0, (s + 1) / 20))
        if (s + 1) % 25 == 0 and lab.accuracy(P) >= 0.9: return s + 1
    return None

def job(sched, seed, t0, n, win):
    ref = lab.load("1_pretrained"); f = np.load(f"wtraj_{sched}_{seed}.npz"); traj = f["traj"]; names, sizes = list(f["names"]), list(f["sizes"])
    i0, i1 = t0 // EVERY, (t0 + n) // EVERY; true = traj[i1].astype(np.float64)
    cands = {"real_t0": traj[i0].astype(np.float64), "line": traj[i0] + (traj[i0] - traj[i0 - 10]) * ((i1 - i0) / 10),
             "system": forecast(traj, i0, i1 - i0, win), "real_t0+n": true}
    out = {}
    for name, w in cands.items():
        P = unflat(w, names, sizes, ref)
        out[name] = {"acc": lab.accuracy(P), "dist_to_future": float(np.linalg.norm(w - true) / (np.linalg.norm(traj[i0] - true) + 1e-12)),
                     "steps_to_90": cont(P, seed + 50)}
    return f"{sched}_{seed}_{t0}_{n}_{win}", out

if __name__ == "__main__":
    jobs = [(sch, sd, t0, n, win) for sch in ("const",) for sd in (300, 301, 302) for t0 in (150, 250) for n in (50, 100) for win in (None, 30)]
    with Pool(2) as p:
        res = dict(p.starmap(job, jobs))
    for k, v in res.items(): print(k, {a: (b["acc"], round(b["dist_to_future"], 2), b["steps_to_90"]) for a, b in v.items()}, flush=True)
    json.dump(res, open("exp_forecast.json", "w"), indent=1)
