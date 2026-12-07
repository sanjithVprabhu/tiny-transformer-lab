"""The user's three hypotheses, as measurements.
 H1 linear matrix rule : is each weight matrix's total update a simple outer product (rank-1, u v^T)?
     - singular-value energy of every Delta W; - accuracy when every Delta W is replaced by its rank-1 / rank-2 part;
     - is the rank-1 direction visible early (step 100 vs final)?
 H2 one-block extrapolation : does each block (tensor) move in its own straight line, so it can be extrapolated alone?
     - per-block cosine between early displacement and final displacement;
     - extrapolate each block separately with its own line-searched step, at step 100 and 200.
 H3 information budget : given the axes, how many bits does the task take, and how many examples supply them?
     - tolerance of the solution along each of 5 axes (how far before accuracy < 90%) -> bits = log2(range / tolerance);
     - fewest examples: k = 2, 5 axes trained on n = 1, 2, 3, 5 new problems.
"""
import json, sys, numpy as np
import lab, model as M, data as Dt
from exp_axes import unflat, AdamVec, fixed

P0 = lab.load("1_pretrained"); TH0 = lab.flat(P0); V = np.load("axes_pca.npy"); train_pairs, _ = Dt.split_pairs()
bt = lambda rng, pool: lab.encode([pool[i] for i in rng.integers(0, len(pool), 64)])
MATS = [k for k in lab.NAMES if P0[k].ndim == 2]

def run_full(seed=900):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3); snaps = {}
    for s in range(600):
        _, G = lab.grad(P, bt(rng, lab.pool_pairs)); o.step(P, G, M.lr_schedule(s, 600, 50))
        if (s + 1) % 50 == 0: snaps[s + 1] = {k: v.copy() for k, v in P.items()}
    return snaps

def rank_r(D, r):
    U, S, Vt = np.linalg.svd(D, full_matrices=False); return (U[:, :r] * S[:r]) @ Vt[:r]

def H1(snaps):
    F = snaps[600]; out = {"energy_top1": {}, "energy_top2": {}}
    for k in MATS:
        S = np.linalg.svd(F[k] - P0[k], compute_uv=False); e = S ** 2 / (S ** 2).sum()
        out["energy_top1"][k] = round(float(e[0]), 3); out["energy_top2"][k] = round(float(e[:2].sum()), 3)
    for r in (1, 2, 4):
        Q = {k: (P0[k] + rank_r(F[k] - P0[k], r)) if k in MATS else F[k] for k in F}
        out[f"acc with rank-{r} updates"] = lab.accuracy(Q)
    out["acc full"] = lab.accuracy(F)
    early = {}
    for k in MATS:
        Ue, _, Vte = np.linalg.svd(snaps[100][k] - P0[k]); Uf, _, Vtf = np.linalg.svd(F[k] - P0[k])
        early[k] = round(float(abs(Ue[:, 0] @ Uf[:, 0]) * abs(Vte[0] @ Vtf[0])), 3)
    out["rank-1 direction at step 100 vs final (|cos u| x |cos v|)"] = early
    return out

def H2(snaps):
    F = snaps[600]; out = {"block straightness": {}}
    for T in (100, 200):
        out["block straightness"][T] = {k: round(float(abs(((snaps[T][k] - snaps[T - 50][k]).ravel()) @ ((F[k] - snaps[T][k]).ravel()))
                                   / (np.linalg.norm(snaps[T][k] - snaps[T - 50][k]) * np.linalg.norm(F[k] - snaps[T][k]) + 1e-12)), 3)
                                        for k in lab.NAMES}
        Q = {k: v.copy() for k, v in snaps[T].items()}; chosen = {}
        for _ in range(2):
            for k in lab.NAMES:
                d = snaps[T][k] - snaps[T - 50][k]; base = Q[k].copy(); best = (lab.grad(Q, fixed)[0], 0.0)
                for a in (0.5, 1, 2, 4, 8):
                    Q[k] = base + a * d; L = lab.grad(Q, fixed)[0]
                    if L < best[0]: best = (L, a)
                Q[k] = base + best[1] * d; chosen[k] = chosen.get(k, 0) + best[1]
        out[f"extrapolate per block at {T}"] = {"loss before": round(lab.grad(snaps[T], fixed)[0], 4),
                                                 "loss after": round(lab.grad(Q, fixed)[0], 4),
                                                 "acc before": lab.accuracy(snaps[T]), "acc after": lab.accuracy(Q),
                                                 "acc of normal training 50 steps later": lab.accuracy(snaps[T + 50]),
                                                 "blocks that moved": {k: v for k, v in chosen.items() if v}}
    return out

def train_z(k, pool, seed=0, steps=600):
    Vk = V[:k].T; rng = np.random.default_rng(seed); z = np.zeros(k); o = AdamVec(k, 0.05)
    for s in range(steps):
        g = Vk.T @ lab.flat(lab.grad(unflat(TH0 + Vk @ z), bt(rng, pool))[1]); g *= min(1, 1 / (np.linalg.norm(g) + 1e-12))
        o.step(z, g, M.lr_schedule(s, steps, 50))
    return z

def H3():
    out = {}; Vk = V[:5].T; z = train_z(5, train_pairs[2200:3200]); out["z (5 axes)"] = z.round(3).tolist()
    out["acc at z"] = lab.accuracy(unflat(TH0 + Vk @ z)); tol = {}
    for i in range(5):
        span = max(abs(z[i]), 1.0); ok = []
        for f in np.linspace(-1, 1, 21):
            zz = z.copy(); zz[i] += f * span; ok.append((round(float(f * span), 3), lab.accuracy(unflat(TH0 + Vk @ zz))))
        good = [d for d, a in ok if a >= 0.9]; width = (max(good) - min(good)) if good else 0.0
        tol[f"axis {i+1}"] = {"coordinate": round(float(z[i]), 3), "width of >=90% window": round(width, 3),
                              "bits ~ log2(|coord| / width)": round(float(np.log2(max(abs(z[i]), 1e-3) / max(width, 1e-3))), 2) if width else None,
                              "scan": ok}
    out["tolerance"] = tol
    few = {}
    for k in (2, 5):
        for n in (1, 2, 3, 5):
            accs = [lab.accuracy(unflat(TH0 + V[:k].T @ train_z(k, train_pairs[2200 + 10 * s: 2200 + 10 * s + n], seed=s))) for s in (0, 1)]
            few[f"k={k}, n={n}"] = accs; print(k, n, accs, flush=True)
    out["fewest examples"] = few
    return out

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "H3": r = H3()
    else:
        snaps = run_full(); r = {"H1": H1(snaps), "H2": H2(snaps)}
    print(json.dumps(r, default=str)[:6000], flush=True); json.dump(r, open(f"exp_hyp_{which}.json", "w"), default=str)
