import json, numpy as np, model as M
from multiprocessing import Pool
import lab, exp_controls as C
fixed = lab.encode([lab.pool_pairs[i] for i in range(0, 1000, 8)])
def job(a):
    kind, lr, seed = a
    P0 = C.tele("steepest")[0] if kind == "teleport" else lab.load("1_pretrained")
    rng = np.random.default_rng(seed); P = {k: v.copy() for k, v in P0.items()}; o = C.SGDM(P, lr); out = []
    for s in range(600):
        _, G = lab.grad(P, lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]))
        if not all(np.isfinite(g).all() for g in G.values()): return kind, lr, seed, "diverged at %d" % s
        o.step(P, G, M.lr_schedule(s, 600, 50))
        if (s + 1) in (100, 300, 600): out.append((s + 1, round(lab.grad(P, fixed)[0], 3)))
    return kind, lr, seed, out + [("acc", lab.accuracy(P))]
if __name__ == "__main__":
    jobs = [(k, lr, s) for lr in (0.01, 0.03, 0.1) for k in ("baseline", "teleport") for s in (200, 201)]
    with Pool(2) as p: res = p.map(job, jobs)
    for r in res: print(r)
    json.dump(res, open("exp_sgd_detail.json", "w"))
