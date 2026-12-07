"""Deep round. python3 exp_deep.py <A|C2|E1|C1|B3|B1>"""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M, data as Dt
from exp_axes import unflat, AdamVec, fixed

P0 = lab.load("1_pretrained"); TH0 = lab.flat(P0); V = np.load("axes_pca.npy")
train_pairs, _ = Dt.split_pairs()
bt = lambda rng, pool: lab.encode([pool[i] for i in rng.integers(0, len(pool), 64)])
gflat = lambda th, b: lab.flat(lab.grad(unflat(th), b)[1])
def hvp(th, v, b, e=1e-4): return (gflat(th + e * v, b) - gflat(th - e * v, b)) / (2 * e)
cos = lambda a, b: float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def lanczos_top(th, b, k=12):
    n = th.size; rng = np.random.default_rng(0); q = rng.standard_normal(n); q /= np.linalg.norm(q)
    Q = [q]; a, bb = [], []; qp, beta = np.zeros(n), 0.
    for j in range(k):
        w = hvp(th, Q[-1], b) - beta * qp; al = w @ Q[-1]; w -= al * Q[-1]
        for qq in Q: w -= (w @ qq) * qq
        beta = np.linalg.norm(w); a.append(al); bb.append(beta); qp = Q[-1]; Q.append(w / beta)
    T = np.diag(a) + np.diag(bb[:-1], 1) + np.diag(bb[:-1], -1); lam, U = np.linalg.eigh(T)
    return lam, np.array(Q[:k]).T @ U                     # ascending eigenvalues, Ritz vectors

def newton_cg(th, g, b, damp, iters=20):
    """Solve (H + damp I) d = g by conjugate gradients (stops if negative curvature appears)."""
    d = np.zeros_like(g); r = g.copy(); p = r.copy(); rr = r @ r
    for _ in range(iters):
        Ap = hvp(th, p, b) + damp * p; pAp = p @ Ap
        if pAp <= 0: break
        a = rr / pAp; d += a * p; r -= a * Ap; rn = r @ r
        if rn < 1e-10 * (g @ g): break
        p = r + (rn / rr) * p; rr = rn
    return d

# ---------------------------------------------------------------- A1 + A2
def testA():
    rng = np.random.default_rng(905); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3); snaps = {0: TH0.copy()}
    for s in range(600):
        _, G = lab.grad(P, bt(rng, lab.pool_pairs)); o.step(P, G, M.lr_schedule(s, 600, 50))
        if s + 1 in (25, 50, 100, 150, 200, 250): snaps[s + 1] = lab.flat(P)
    thF = lab.flat(P); rows = []
    for t, th in snaps.items():
        rem = thF - th; g = gflat(th, fixed)
        lam, U = lanczos_top(th, fixed); top = U[:, -1]
        Gs = U[:, -5:]; defl = g - Gs @ (Gs.T @ g)
        nd1 = newton_cg(th, g, fixed, 1.0); nd01 = newton_cg(th, g, fixed, 0.1)
        rows.append(dict(step=t, gradient=cos(g, rem), path_so_far=cos(th - TH0, rem) if t else None, stiffest=cos(top, rem),
                         grad_minus_stiff=cos(defl, rem), newton_damp1=cos(nd1, rem), newton_damp01=cos(nd01, rem),
                         known_axis_v1=cos(V[0], rem)))
        print(rows[-1], flush=True)
    json.dump(rows, open("exp_deep_A.json", "w"))
    # A2: at step 50 and 100, jump along the Newton direction with a line search, then continue AdamW; steps to 90%
    out = {}
    for T in (50, 100):
        for seed in (905, 906, 907):
            rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3); hit = None
            for s in range(600):
                if s == T:
                    th = lab.flat(P); d = newton_cg(th, gflat(th, fixed), fixed, 1.0); best = (lab.grad(P, fixed)[0], 0)
                    for al in (0.25, 0.5, 1, 2, 4, 8):
                        L = lab.grad(unflat(th - al * d), fixed)[0]
                        if L < best[0]: best = (L, al)
                    for k, x in unflat(th - best[1] * d).items(): P[k][...] = x
                    out.setdefault(f"jump at {T}: chosen step", []).append(best[1])
                _, G = lab.grad(P, bt(rng, lab.pool_pairs)); o.step(P, G, M.lr_schedule(s, 600, 50))
                if (s + 1) % 25 == 0 and lab.accuracy(P) >= 0.9: hit = s + 1; break
            out.setdefault(f"jump at {T}", []).append(hit)
    print(out, flush=True); json.dump({"rows": rows, "A2": out}, open("exp_deep_A.json", "w"))

# ---------------------------------------------------------------- C2 + D2: axes count x data size, on NEW problems
def sub(a):
    k, n, seed = a; pool = train_pairs[2200:2200 + n]; Vk = V[:k].T
    rng = np.random.default_rng(seed); z = np.zeros(k); o = AdamVec(k, 0.05)
    for s in range(600):
        g = Vk.T @ gflat(TH0 + Vk @ z, bt(rng, pool)); g *= min(1, 1 / (np.linalg.norm(g) + 1e-12)); o.step(z, g, M.lr_schedule(s, 600, 50))
    return a, lab.accuracy(unflat(TH0 + Vk @ z))
def full_small(a):
    n, seed = a; r = lab.train(seed, pool=train_pairs[2200:2200 + n], every=600, stop=2.0); return a, r["curve"][-1][1]
def testC2():
    with Pool(2) as p:
        r1 = p.map(sub, [(k, n, 0) for k in (1, 2, 5, 10, 20) for n in (10, 30, 100, 1000)])
        r2 = p.map(full_small, [(n, 0) for n in (10, 30, 100, 1000)])
    out = {"subspace": {f"k={a[0]}, n={a[1]}": v for a, v in r1}, "full model": {f"n={a[0]}": v for a, v in r2}}
    print(json.dumps(out, indent=0), flush=True); json.dump(out, open("exp_deep_C2.json", "w"))

# ---------------------------------------------------------------- E1: map of the (v1, v2) plane
def testE1():
    fin = json.load(open("exp_butterfly_track.json"))[-1]; c1, c2 = fin["along_v1"], fin["along_v2"]
    xs = np.linspace(-0.25, 1.5, 15); ys = np.linspace(-1.5, 2.5, 15); L = []; A = []
    for y in ys:
        rl, ra = [], []
        for x in xs:
            Q = unflat(TH0 + x * c1 * V[0] + y * c2 * V[1]); rl.append(round(lab.grad(Q, fixed)[0], 4)); ra.append(lab.accuracy(Q))
        L.append(rl); A.append(ra); print(round(float(y), 2), ra, flush=True)
    path = [(r["along_v1"] / c1, r["along_v2"] / c2) for r in json.load(open("exp_butterfly_track.json"))]
    json.dump({"x": xs.tolist(), "y": ys.tolist(), "loss": L, "acc": A, "path": path, "c1": c1, "c2": c2}, open("exp_deep_E1.json", "w"))

# ---------------------------------------------------------------- C1: do the addition axes help other skills?
def testC1():
    import exp_flavours2 as F
    res = {}
    for f in ("add3", "reverse", "sort"):
        for k in (2, 10):
            Vk = V[:k].T; rng = np.random.default_rng(0); z = np.zeros(k); o = AdamVec(k, 0.05)
            for s in range(600):
                items = [F.TRAIN[f][i] for i in rng.integers(0, 2000, 64)]
                g = Vk.T @ gflat(TH0 + Vk @ z, F.enc(items)); g *= min(1, 1 / (np.linalg.norm(g) + 1e-12)); o.step(z, g, M.lr_schedule(s, 600, 50))
            res[f"{f}, k={k}"] = F.acc(unflat(TH0 + Vk @ z), f); print(f, k, res[f"{f}, k={k}"], flush=True)
    json.dump(res, open("exp_deep_C1.json", "w"))

# ---------------------------------------------------------------- B3: longer momentum memory
class AdamB(M.AdamW):
    def __init__(self, P, lr, b1): super().__init__(P, lr, betas=(b1, 0.99))
def b3(a):
    b1, lr, seed = a; rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = AdamB(P, lr, b1)
    for s in range(600):
        _, G = lab.grad(P, bt(rng, lab.pool_pairs)); o.step(P, G, M.lr_schedule(s, 600, 50))
        if (s + 1) % 25 == 0 and lab.accuracy(P) >= 0.9: return a, s + 1
    return a, None
def testB3():
    arms = [(b1, lr) for b1 in (0.95, 0.98) for lr in (2e-3, 4e-3)]
    with Pool(2) as p: r = p.map(b3, [(b1, lr, s) for (b1, lr) in arms for s in range(200, 208)])
    out = {f"beta1={b1}, lr={lr}": [h for (a, h) in r if a[0] == b1 and a[1] == lr] for (b1, lr) in arms}
    print(out, flush=True); json.dump(out, open("exp_deep_B3.json", "w"))

# ---------------------------------------------------------------- B1: Newton-CG training
def b1(seed, steps=120, damp=1.0):
    rng = np.random.default_rng(seed); th = TH0.copy(); evals = 0
    for s in range(steps):
        b = bt(rng, lab.pool_pairs); g = gflat(th, b); evals += 1
        d = newton_cg(th, g, b, damp, iters=10); evals += 20
        best = (lab.grad(unflat(th), b)[0], 0.0)
        for al in (0.1, 0.3, 1.0):
            L = lab.grad(unflat(th - al * d), b)[0]; evals += 1
            if L < best[0]: best = (L, al)
        th = th - best[1] * d
        if (s + 1) % 10 == 0:
            a = lab.accuracy(unflat(th))
            if a >= 0.9: return seed, {"steps": s + 1, "grad_evals": evals}
    return seed, {"steps": None, "grad_evals": evals, "final_acc": lab.accuracy(unflat(th))}
def testB1():
    with Pool(2) as p: r = p.map(b1, [200, 201, 202, 203])
    print(r, flush=True); json.dump(r, open("exp_deep_B1.json", "w"))

if __name__ == "__main__":
    {"A": testA, "C2": testC2, "E1": testE1, "C1": testC1, "B3": testB3, "B1": testB1}[sys.argv[1]]()
