"""Bigger-model benchmark: is the symmetry step-size rule still better than tuned global AdamW, LAMB, and muP-style
transfer, on a model ~7x larger (D=64, 4 layers, 4 heads, H=128, ~168k params)?
  python3 bench_big.py pretrain      -> snap_big_pretrained.npz
  python3 bench_big.py rule          -> snap_big_rule.npz   (steepest rescaling along exact symmetries)
  python3 bench_big.py arms <seeds>  -> bench_big.json
"""
import json, sys, time, numpy as np
import model as M
M.CFG.update(D=64, n_layers=4, n_heads=4, H=128)          # defaults everywhere point at this same dict
import lab, exp_suite as X, data as Dt
from multiprocessing import Pool
from exp_flavour_schedule import tok, pre_texts
X.L2 = (0, 1, 2, 3)

def setnames(P): lab.NAMES = list(P.keys())

def pretrain(steps=1500):
    V = len(tok.vocab); P = M.init_params(V, M.CFG, seed=0); setnames(P)
    rng = np.random.default_rng(0); o = M.AdamW(P, 3e-3); t0 = time.time()
    for s in range(steps):
        seqs = [tok.encode(pre_texts[i], bos=True, eos=True) for i in rng.integers(0, 50000, 64)]
        T = max(map(len, seqs)); arr = np.full((64, T), 0)
        for i, q in enumerate(seqs): arr[i, :len(q)] = q
        inp, tgt = arr[:, :-1], arr[:, 1:]; mask = (tgt != 0).astype(float)
        L, G = lab.grad(P, (inp, tgt, mask)); o.step(P, G, M.lr_schedule(s, steps, 100))
        if s % 250 == 0: print("pretrain", s, round(L, 4), f"{time.time()-t0:.0f}s", flush=True)
    np.savez("snap_big_pretrained.npz", **P)

def load(name):
    z = np.load(name); P = {k: z[k].astype(float).copy() for k in z}; setnames(P); return P

def rule():
    P = load("snap_big_pretrained.npz")
    b = lab.encode([lab.pool_pairs[i] for i in range(0, 1000, 8)])
    names = [f"{l}.{n}" for l in X.L2 for n in ("qk", "vo", "ud", "n1", "n2")] + ["nf"]
    z = {n: 0.0 for n in names}; sc = lambda zz: float(np.linalg.norm(lab.flat(lab.grad(X.apply_scalars(P, zz), b)[1])))
    best = sc(z); print("grad before", best)
    for _ in range(2):
        for n in names:
            for v in np.linspace(-0.7, 0.7, 8):
                t = dict(z); t[n] = v; s = sc(t)
                if s > best: best, z = s, t
    Q = X.apply_scalars(P, z); print("grad after", best, "loss check", lab.grad(P, b)[0], lab.grad(Q, b)[0])
    np.savez("snap_big_rule.npz", **Q); json.dump(z, open("snap_big_rule_z.json", "w"))

class LAMB(M.AdamW):
    """AdamW direction, then each tensor's step rescaled to lr * |W| (trust ratio). Gains/E/Wout included."""
    def step(self, P, G, lr_scale=1.0, clip=1.0):
        norm = np.sqrt(sum(np.sum(g * g) for g in G.values())); sc = min(1.0, clip / (norm + 1e-12)); self.t += 1
        for k in P:
            g = G[k] * sc
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g; self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            u = (self.m[k] / (1 - self.b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - self.b2 ** self.t)) + self.eps)
            if P[k].ndim == 2 and k != "E": u = u + self.wd * P[k]
            r = np.linalg.norm(P[k]) / (np.linalg.norm(u) + 1e-12)
            P[k] -= self.lr * lr_scale * r * u
        return float(norm)

class PerBlock(M.AdamW):
    def __init__(self, P, lr, mult): super().__init__(P, lr); self.mult = mult
    def step(self, P, G, lr_scale=1.0, clip=1.0):
        saved = self.lr; out = None
        norm = np.sqrt(sum(np.sum(g * g) for g in G.values())); sc = min(1.0, clip / (norm + 1e-12)); self.t += 1
        for k in P:
            g = G[k] * sc
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g; self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            P[k] -= saved * lr_scale * self.mult[k] * mh / (np.sqrt(vh) + self.eps)
            if P[k].ndim == 2 and k != "E": P[k] -= saved * lr_scale * self.wd * P[k]
        return float(norm)

from exp_flavour_schedule import ev as EVP
EV_PROMPTS = np.array([tok.encode(Dt.prompt(a, b), bos=True) for a, b in EVP[:100]])
def accuracy(P):
    out = M.generate(P, EV_PROMPTS, max_new=26, eos=2, temperature=0.0); ok = 0
    for (a, b), row in zip(EVP[:100], out):
        row = list(row); text = tok.decode(row[: row.index(2)] if 2 in row else row); ok += Dt.parse_answer(text) == a + b
    return ok / 100

def run(arm, seed, steps=600):
    P = load("snap_big_rule.npz" if arm.startswith("symmetry rule") else "snap_big_pretrained.npz")
    lr = float(arm.split()[-1])
    if arm.startswith("LAMB"): o = LAMB(P, lr)
    elif arm.startswith("muP"):
        o = PerBlock(P, lr, {k: (32 / 64 if (P[k].ndim == 2 and k != "E") else 1.0) for k in P})
    else: o = M.AdamW(P, lr)
    rng = np.random.default_rng(seed); curve = []
    for s in range(steps):
        L, G = lab.grad(P, lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]))
        if not np.isfinite(L): return None, curve
        o.step(P, G, M.lr_schedule(s, steps, 50))
        if (s + 1) % 50 == 0:
            a = accuracy(P); curve.append((s + 1, a))
            if a >= 0.9: return s + 1, curve
    return None, curve

ARMS = ["AdamW 2e-3", "AdamW 4e-3", "symmetry rule (AdamW) 2e-3", "LAMB 0.01", "LAMB 0.02", "muP transfer (from small model's best) 4e-3"]
def job(a): return a[0], a[1], run(*a)

if __name__ == "__main__":
    if sys.argv[1] == "pretrain": pretrain()
    elif sys.argv[1] == "rule": rule()
    else:
        seeds = range(300, 300 + int(sys.argv[2])); t0 = time.time()
        with Pool(2) as p: res = p.map(job, [(a, s) for a in ARMS for s in seeds])
        out = {}
        for a in ARMS:
            rs = [r for r in res if r[0] == a]
            out[a] = {"summary": lab.summarise([r[2][0] for r in rs]), "curves": [r[2][1] for r in rs]}
            print(a, out[a]["summary"], flush=True)
        json.dump(out, open("bench_big.json", "w"), indent=1); print(f"done {time.time()-t0:.0f}s")
