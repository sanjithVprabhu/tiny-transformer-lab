"""Follow-up on the bigger model, four-skill mix, same seeds (500-502) as exp_flavours_big.json:
  progress      : sample flavour f with p ∝ max(L_prev - L_now, 0) + floor  (how fast it is being learned)
  hybrid        : p ∝ L_now * (1 + relative drop)                           (unlearned AND moving)
  loss-prop + rule(mix) : loss-proportional mixing, symmetry step-size rule searched on the four-skill mix
"""
import json, sys, numpy as np
import bench_big as B
import exp_flavours2 as F, exp_suite as X, lab, model as M
from multiprocessing import Pool

def rule_on_mix():
    P = B.load("snap_big_pretrained.npz")
    b = F.enc([x for f in F.FL for x in F.HELD[f]])
    names = [f"{l}.{n}" for l in X.L2 for n in ("qk", "vo", "ud", "n1", "n2")] + ["nf"]
    z = {n: 0.0 for n in names}; sc = lambda zz: float(np.linalg.norm(lab.flat(lab.grad(X.apply_scalars(P, zz), b)[1])))
    best = sc(z)
    for _ in range(2):
        for n in names:
            for v in np.linspace(-0.7, 0.7, 8):
                t = dict(z); t[n] = v; s = sc(t)
                if s > best: best, z = s, t
    np.savez("snap_big_rule_mix.npz", **X.apply_scalars(P, z)); print("rule on mix", best, z, flush=True)

def run(mix, start, seed, steps=1000, lr=2e-3, K=25, floor=0.05):
    P = B.load(start); rng = np.random.default_rng(seed); o = M.AdamW(P, lr)
    w = np.ones(4) / 4; prev = None; done = {}; log = []
    for s in range(steps):
        if s % K == 0:
            L = np.array([lab.grad(P, F.HELD_B[f])[0] for f in F.FL])
            if mix == "loss-prop": sc = L
            elif prev is not None and mix == "progress": sc = np.maximum(prev - L, 0)
            elif prev is not None and mix == "hybrid": sc = L * (1 + np.maximum(prev - L, 0) / np.maximum(prev, 1e-9))
            else: sc = np.ones(4)
            prev = L
            if sc.sum() <= 0: sc = np.ones(4)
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

ARMS = [("progress", "snap_big_pretrained.npz"), ("hybrid", "snap_big_pretrained.npz"), ("loss-prop", "snap_big_rule_mix.npz")]
def job(a): return a, run(*a)

if __name__ == "__main__":
    if sys.argv[1] == "rule": rule_on_mix(); sys.exit()
    with Pool(2) as p: res = p.map(job, [(m, st, s) for (m, st) in ARMS for s in (500, 501, 502)])
    out = {}
    for m, st in ARMS:
        name = m + (" + rule(mix)" if "rule" in st else " + plain")
        rs = [r for (a, r) in res if a[0] == m and a[1] == st]
        out[name] = {"hits": [r["hit"] for r in rs], "done_at": [r["done_at"] for r in rs], "logs": [r["log"] for r in rs]}
        print(name, out[name]["hits"], out[name]["done_at"], flush=True)
    json.dump(out, open("exp_flavours_big2.json", "w"))
