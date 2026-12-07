"""H3 'system of equations / intersection': the best model must satisfy every simple task, so it lies in the
intersection of each task's solution set. Can we build it from single-task solutions instead of training on everything?
 T  : train each of the 4 skills ALONE from the pretrained model (800 steps). Keep its task vector tau_f = theta_f - theta0,
      its top-2 path axes, and its accuracy.
 a  : geometry of the four task vectors: pairwise cosines; how much of each lies in the span of the other three.
 b  : task arithmetic: theta0 + lam * sum(tau_f), lam in a grid -> accuracy on all four skills.
 c  : intersection in a small space: basis = top-2 axes of every task (8 directions). Train only those 8 numbers on
      n = 3 or 30 examples per skill -> accuracy on all four. (Reference: full multi-task training, uniform, 1500 steps:
      add3 58-66%.)
 d  : continuation (follow the solution from an easier task): add3 starting from the add-only solution vs from theta0.
"""
import json, numpy as np
from multiprocessing import Pool
import lab, model as M
import exp_flavours2 as F
from exp_axes import unflat, AdamVec

TH0 = lab.flat(lab.load("1_pretrained"))
def single(f, steps=800, seed=0, start=None):
    rng = np.random.default_rng(seed); P = unflat(start.copy()) if start is not None else lab.load("1_pretrained")
    o = M.AdamW(P, 2e-3); path = []; th_s = lab.flat(P); hit = None
    for s in range(steps):
        _, G = lab.grad(P, F.enc([F.TRAIN[f][i] for i in rng.integers(0, 2000, 64)])); o.step(P, G, M.lr_schedule(s, steps, 50))
        if s % 5 == 4: path.append(lab.flat(P) - th_s)
        if hit is None and (s + 1) % 50 == 0 and F.acc(P, f) >= 0.9: hit = s + 1
    X = np.array(path); Vt = np.linalg.svd(X, full_matrices=False)[2][:2]
    return f, {"tau": lab.flat(P) - TH0, "axes": Vt, "acc": {g: F.acc(P, g) for g in F.FL}, "hit": hit}

def accs(th): Q = unflat(th); return {g: F.acc(Q, g) for g in F.FL}

def sub(a):
    n, seed, basis = a; Bm = np.load("inter_basis.npy"); k = Bm.shape[1]; rng = np.random.default_rng(seed); z = np.zeros(k); o = AdamVec(k, 0.1)
    pools = {f: F.TRAIN[f][1000 + 10 * seed: 1000 + 10 * seed + n] for f in F.FL}
    for s in range(800):
        items = [pools[f][rng.integers(n)] for f in F.FL for _ in range(16)]
        g = Bm.T @ lab.flat(lab.grad(unflat(TH0 + Bm @ z), F.enc(items))[1]); g *= min(1, 1 / (np.linalg.norm(g) + 1e-12))
        o.step(z, g, M.lr_schedule(s, 800, 50))
    return a, accs(TH0 + Bm @ z)

if __name__ == "__main__":
    with Pool(2) as p: T = dict(p.map(single, F.FL))
    out = {"T single-task results": {f: {"acc on all skills": T[f]["acc"], "steps to 90% on own skill": T[f]["hit"]} for f in F.FL}}
    print(out, flush=True)
    taus = np.array([T[f]["tau"] for f in F.FL]); nrm = taus / np.linalg.norm(taus, axis=1, keepdims=True)
    out["a cosines"] = {f"{F.FL[i]} vs {F.FL[j]}": round(float(nrm[i] @ nrm[j]), 3) for i in range(4) for j in range(i + 1, 4)}
    span = {}
    for i, f in enumerate(F.FL):
        O = np.delete(taus, i, 0).T; coef = np.linalg.lstsq(O, taus[i], rcond=None)[0]
        span[f] = round(float(np.linalg.norm(O @ coef) ** 2 / np.linalg.norm(taus[i]) ** 2), 3)
    out["a share of each task vector inside the span of the other three"] = span
    out["b task arithmetic"] = {str(lam): accs(TH0 + lam * taus.sum(0)) for lam in (0.25, 0.5, 0.75, 1.0)}
    print(out["a cosines"], span, out["b task arithmetic"], flush=True)
    Bm = np.linalg.qr(np.vstack([T[f]["axes"] for f in F.FL]).T)[0]; np.save("inter_basis.npy", Bm)
    with Pool(2) as p: r = p.map(sub, [(n, s, 8) for n in (3, 30) for s in (0, 1)])
    out["c intersection in 8 numbers"] = {f"{a[0]} examples per skill, seed {a[1]}": v for a, v in r}
    print(out["c intersection in 8 numbers"], flush=True)
    th_add = TH0 + T["add"]["tau"]
    with Pool(2) as p: d = p.starmap(single, [("add3", 800, 1, th_add), ("add3", 800, 1, None)])
    out["d continuation: add3 steps to 90%"] = {"starting from the add solution": d[0][1]["hit"], "starting from pretrained": d[1][1]["hit"],
                                                 "add accuracy kept after add3 training (from add solution)": d[0][1]["acc"]["add"]}
    print(out["d continuation: add3 steps to 90%"], flush=True)
    json.dump(out, open("exp_h_inter.json", "w"), default=str)
