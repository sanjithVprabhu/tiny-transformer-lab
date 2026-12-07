"""A1 + B2: watch the jump in slow motion. Every 10 steps record loss, accuracy, gradient, top Hessian
eigenvalues (Lanczos), flavour forces and their cosine, and the gradient-noise scale tr(Sigma)/|g|^2."""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M, data as Dt
from exp_flavour_schedule import by_f, encode, accuracy

fixed = encode([lab.pool_pairs[i] for i in range(0, 1000, 8)])            # 125 examples
carry = encode([p for f in (2, 3) for p in by_f[f][:40]])
nocar = encode([p for f in (0, 1) for p in by_f[f][:40]])
singles = [lab.pool_pairs[i] for i in range(1, 1000, 31)][:32]

def lanczos(P, b, k=12):
    th = lab.flat(P); n = th.size; rng = np.random.default_rng(0)
    def unflat(v):
        out, i = {}, 0
        for kk in lab.NAMES: m = P[kk].size; out[kk] = v[i:i+m].reshape(P[kk].shape); i += m
        return out
    def hvp(v, e=1e-4):
        return (lab.flat(lab.grad(unflat(th + e * v), b)[1]) - lab.flat(lab.grad(unflat(th - e * v), b)[1])) / (2 * e)
    q = rng.standard_normal(n); q /= np.linalg.norm(q); Q = [q]; a, bt = [], []; qp, beta = np.zeros(n), 0.
    for j in range(k):
        w = hvp(Q[-1]) - beta * qp; al = w @ Q[-1]; w -= al * Q[-1]
        for qq in Q: w -= (w @ qq) * qq
        beta = np.linalg.norm(w); a.append(al); bt.append(beta); qp = Q[-1]; Q.append(w / beta)
    T = np.diag(a) + np.diag(bt[:-1], 1) + np.diag(bt[:-1], -1)
    return sorted(np.linalg.eigvalsh(T))[::-1]

def run(seed):
    rows = []
    def hook(s, P):
        if s > 460: return
        L, G = lab.grad(P, fixed); g = lab.flat(G)
        gc = lab.flat(lab.grad(P, carry)[1]); gn = lab.flat(lab.grad(P, nocar)[1])
        per = np.array([lab.flat(lab.grad(P, encode([x]))[1]) for x in singles])
        mean = per.mean(0); trS = ((per - mean) ** 2).sum(1).mean()
        eig = lanczos(P, fixed)
        rows.append(dict(step=s, loss=round(L, 4), acc=accuracy(P), grad=round(float(np.linalg.norm(g)), 4),
                         eig=[round(float(x), 2) for x in eig[:5]], eig_min=round(float(eig[-1]), 3),
                         cos_carry_nocarry=round(float(gc @ gn / np.linalg.norm(gc) / np.linalg.norm(gn)), 3),
                         noise_scale=round(float(trS / (mean @ mean)), 1)))
    r = lab.train(seed, steps=600, hook=hook, hook_every=10, every=600)
    return seed, rows

if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1:]]
    with Pool(2) as p: out = dict(p.map(run, seeds))
    json.dump(out, open("exp_A1.json", "w"))
    for s, rows in out.items():
        print("seed", s)
        for r in rows[::3]: print(r)
