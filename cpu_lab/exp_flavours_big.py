"""Four-skill mix on the ~7x bigger model, 2x2 design:
   data mix  : uniform  vs  loss-proportional (feed what isn't learned yet)
   geometry  : plain start  vs  symmetry rule (steepest rescaling, i.e. per-block step sizes)
Accuracy on all four skills every 25 steps; metric = steps until every skill >= 90% (cap 1000)."""
import json, sys, numpy as np
import bench_big as B                      # sets the big config first
import exp_flavours2 as F, lab, model as M
from multiprocessing import Pool

def run(mix, geo, seed, steps=1000, lr=2e-3, K=25, floor=0.05):
    P = B.load("snap_big_rule.npz" if geo == "symmetry rule" else "snap_big_pretrained.npz")
    rng = np.random.default_rng(seed); o = M.AdamW(P, lr); w = np.ones(4) / 4; done = {}; log = []
    for s in range(steps):
        if mix == "loss-prop" and s % K == 0:
            sc = np.array([lab.grad(P, F.HELD_B[f])[0] for f in F.FL])
            w = (1 - 4 * floor) * sc / max(sc.sum(), 1e-12) + floor
        fs = rng.choice(4, 64, p=w)
        _, G = lab.grad(P, F.enc([F.TRAIN[F.FL[i]][rng.integers(2000)] for i in fs]))
        o.step(P, G, M.lr_schedule(s, steps, 50))
        if (s + 1) % 25 == 0:
            a = {f: F.acc(P, f) for f in F.FL}; log.append((s + 1, a, [round(x, 2) for x in w]))
            for f in F.FL:
                if a[f] >= 0.9 and f not in done: done[f] = s + 1
            if all(v >= 0.9 for v in a.values()): return {"hit": s + 1, "done_at": done, "log": log}
    return {"hit": None, "done_at": done, "log": log}

ARMS = [(m, g) for m in ("uniform", "loss-prop") for g in ("plain", "symmetry rule")]
def job(a): return a, run(*a)

if __name__ == "__main__":
    seeds = range(500, 500 + int(sys.argv[1]))
    with Pool(2) as p: res = p.map(job, [(m, g, s) for (m, g) in ARMS for s in seeds])
    out = {}
    for m, g in ARMS:
        rs = [r for (a, r) in res if a[0] == m and a[1] == g]
        out[f"{m} + {g}"] = {"summary": lab.summarise([r["hit"] for r in rs]), "done_at": [r["done_at"] for r in rs],
                             "final": [r["log"][-1][1] for r in rs], "logs": [r["log"] for r in rs]}
        print(f"{m} + {g}", out[f"{m} + {g}"]["summary"]["hits"], out[f"{m} + {g}"]["done_at"], flush=True)
    json.dump(out, open("exp_flavours_big.json", "w"))
