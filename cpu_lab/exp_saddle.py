"""Saddle escape: during the plateau, find the direction of most negative curvature (Lanczos on Hessian-vector
products) and step along it, with a small line search. Compare steps to 90% with the baseline (same seeds).
Cost is counted in gradient evaluations: a normal step = 1; each kick = 2 per HVP + line-search evaluations."""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M

fixed = lab.encode([lab.pool_pairs[i] for i in range(0, 1000, 8)])

def unflat(v, P):
    out, i = {}, 0
    for k in lab.NAMES: n = P[k].size; out[k] = v[i:i+n].reshape(P[k].shape); i += n
    return out

def min_eig(P, k=12):
    th = lab.flat(P); n = th.size; rng = np.random.default_rng(0)
    hvp = lambda v, e=1e-4: (lab.flat(lab.grad(unflat(th + e * v, P), fixed)[1]) - lab.flat(lab.grad(unflat(th - e * v, P), fixed)[1])) / (2 * e)
    q = rng.standard_normal(n); q /= np.linalg.norm(q); Q = [q]; a, b = [], []; qp, beta = np.zeros(n), 0.
    for j in range(k):
        w = hvp(Q[-1]) - beta * qp; al = w @ Q[-1]; w -= al * Q[-1]
        for qq in Q: w -= (w @ qq) * qq
        beta = np.linalg.norm(w); a.append(al); b.append(beta); qp = Q[-1]; Q.append(w / beta)
    T = np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1); lam, U = np.linalg.eigh(T)
    v = np.array(Q[:k]).T @ U[:, 0]; return lam[0], v / np.linalg.norm(v), 2 * k

def run(seed, kick=True, lr=2e-3, steps=600, every=25, from_=25, to=300):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, lr); evals = 0; log = []
    for s in range(steps):
        if kick and from_ <= s <= to and s % every == 0:
            lam, v, c = min_eig(P); evals += c
            if lam < -0.3:
                th = lab.flat(P); L0 = lab.grad(P, fixed)[0]; best = (L0, 0.0); evals += 1
                for al in (0.05, 0.1, 0.2, 0.4, -0.05, -0.1, -0.2, -0.4):
                    L = lab.grad(unflat(th + al * v, P), fixed)[0]; evals += 1
                    if L < best[0]: best = (L, al)
                if best[1]:
                    for k_, x in unflat(th + best[1] * v, P).items(): P[k_][...] = x
                log.append((s, round(float(lam), 2), best[1], round(L0, 4), round(best[0], 4)))
        pairs = [lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]
        _, G = lab.grad(P, lab.encode(pairs)); evals += 1
        o.step(P, G, M.lr_schedule(s, steps, 50))
        if (s + 1) % 25 == 0 and lab.accuracy(P) >= 0.9: return s + 1, evals, log
    return None, evals, log

def job(seed): return seed, run(seed)

if __name__ == "__main__":
    with Pool(2) as p: res = p.map(job, range(200, 210))
    hits = [r[1][0] for r in res]
    print("saddle kick", lab.summarise(hits))
    print("grad evals", [r[1][1] for r in res])
    for s, r in res[:3]: print(s, r[2])
    json.dump({str(s): {"hit": r[0], "evals": r[1], "kicks": r[2]} for s, r in res}, open("exp_saddle.json", "w"))
