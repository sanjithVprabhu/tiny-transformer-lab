"""Controls for the teleport result.
 1. LR-matched: no teleport, but AdamW with per-block learning rates lr / s_k, where s_k is how much the
    teleport scaled block k. Under AdamW this reproduces the teleported run's updates in function space.
    If it matches teleport (~212 steps), the teleport gain = per-block step sizes, not 'steeper slope'.
 2. Random teleport: same-size rescalings with random directions. Is 'steepest' special?
 3. Flattest teleport: rescale to the SMALLEST gradient. If this also helps, steepness is not the reason.
 4. Plain SGD + momentum (no clipping, no Adam): here gradient size really drives step size, so this tests
    the original teleport claim directly. Both arms at several learning rates.
"""
import json, sys, functools, numpy as np
from multiprocessing import Pool
import lab, model as M, exp_suite as X

@functools.lru_cache(None)
def tele(kind, seed=0):
    P = lab.load("1_pretrained")
    if kind == "steepest": return X.teleport("steepest")
    names = [f"{l}.{n}" for l in X.L2 for n in ("qk", "vo", "ud", "n1", "n2")] + ["nf"]
    if kind == "random":
        r = np.random.default_rng(1000 + seed); z = {n: float(r.choice([-0.7, 0.7])) for n in names}
        return X.apply_scalars(P, z), z
    b = lab.encode([lab.pool_pairs[i] for i in range(0, 1000, 8)])
    z = {n: 0.0 for n in names}; sc = lambda zz: float(np.linalg.norm(lab.flat(lab.grad(X.apply_scalars(P, zz), b)[1])))
    best = sc(z)
    for _ in range(2):
        for n in names:
            for v in np.linspace(-0.7, 0.7, 8):
                t = dict(z); t[n] = v; s = sc(t)
                if s < best: best, z = s, t
    return X.apply_scalars(P, z), z

def scales(z):
    ones = {k: np.ones_like(v) for k, v in lab.load("1_pretrained").items()}
    S = X.apply_scalars(ones, z); return {k: float(S[k].flat[0]) for k in S}

class AdamWPerBlock(M.AdamW):
    def __init__(self, P, lr, mult): super().__init__(P, lr); self.mult = mult
    def step(self, P, G, lr_scale=1.0, clip=1.0):
        norm = np.sqrt(sum(np.sum(g * g) for g in G.values())); sc = min(1.0, clip / (norm + 1e-12)); self.t += 1
        lr = self.lr * lr_scale
        for k in P:
            g = G[k] * sc
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g; self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            P[k] -= lr * self.mult[k] * mh / (np.sqrt(vh) + self.eps)
            if P[k].ndim == 2 and k != "E": P[k] -= lr * self.wd * P[k]
        return float(norm)

class SGDM:
    def __init__(self, P, lr, mu=0.9): self.lr, self.mu, self.v = lr, mu, {k: np.zeros_like(x) for k, x in P.items()}
    def step(self, P, G, s):
        for k in P:
            self.v[k] = self.mu * self.v[k] + G[k]; P[k] -= self.lr * s * self.v[k]
        return 0.0

def run_with(seed, P0, opt_factory, steps=600):
    rng = np.random.default_rng(seed); P = {k: v.copy() for k, v in P0.items()}; o = opt_factory(P)
    for s in range(steps):
        pairs = [lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]
        _, G = lab.grad(P, lab.encode(pairs))
        if not all(np.isfinite(g).all() for g in G.values()): return None
        o.step(P, G, M.lr_schedule(s, steps, 50))
        if (s + 1) % 25 == 0 and lab.accuracy(P) >= 0.9: return s + 1
    return None

def arm(name, seed):
    base = lab.load("1_pretrained")
    if name == "LR-matched (no teleport)":
        z = tele("steepest")[1]; S = scales(z)
        return run_with(seed, base, lambda P: AdamWPerBlock(P, 2e-3, {k: 1 / S[k] for k in P}))
    if name == "random teleport": return lab.train(seed, P0=tele("random", seed)[0])["hit"]
    if name == "flattest teleport": return lab.train(seed, P0=tele("flattest")[0])["hit"]
    if name.startswith("SGD"):
        _, kind, lr = name.split(); P0 = tele("steepest")[0] if kind == "teleport" else base
        return run_with(seed, P0, lambda P: SGDM(P, float(lr)))
    raise KeyError(name)

def job(a): return a[0], a[1], arm(*a)

if __name__ == "__main__":
    names = sys.argv[1].split("|"); seeds = range(200, 200 + int(sys.argv[2]))
    with Pool(2) as p: res = p.map(job, [(n, s) for n in names for s in seeds])
    try: allr = json.load(open("exp_controls.json"))
    except FileNotFoundError: allr = {}
    for n in names:
        allr[n] = lab.summarise([h for (m, s, h) in res if m == n]); print(n, allr[n], flush=True)
    json.dump(allr, open("exp_controls.json", "w"), indent=1)
