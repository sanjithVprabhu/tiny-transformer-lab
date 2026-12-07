"""Proper direction, small model.
 P1 predictor from EXAMPLES only (no task label): features from 5 examples of the new task, kernel ridge over the 70
    training tasks (prediction = weighted mix of training directions). Features:
      grad   : gradient at theta0 on the 5 examples
      inner  : where 20 AdamW steps on the 5 examples move the weights (a short 'inner loop')
    kernels: linear and RBF; also nearest-neighbour in feature space. lambda / gamma chosen by 5-fold CV on training tasks.
 P2 how far can a task-code predictor go? additive ceiling (fit on all 99, in-sample), and seed-averaged targets
    (two data orders) with a learning curve.
Scores: cosine, zero-shot accuracy, warm-start steps to 90%.
"""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M, exp_hyper as H, exp_hyper2 as E

D = {c: np.load(f"hyper/task_{c}.npz") for c in H.CS}; TAU = {c: D[c]["tau"] for c in H.CS}
cs = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

def inner(c, steps=20):
    P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3); ex = H.enc(H.items(c, H.shots(c)))
    for s in range(steps): _, G = lab.grad(P, ex); o.step(P, G, 1.0)
    return c, lab.flat(P) - H.TH0

def krr_predict(X, tr, te, Y, kind, lam, gam):
    Xn = {c: X[c] / np.linalg.norm(X[c]) for c in X}
    A = np.array([Xn[c] for c in tr]); Yt = np.array([Y[c] for c in tr])
    def k(U, W):
        if kind == "linear": return U @ W.T
        d2 = (U ** 2).sum(1)[:, None] + (W ** 2).sum(1)[None] - 2 * U @ W.T; return np.exp(-gam * np.maximum(d2, 0))
    alpha = np.linalg.solve(k(A, A) + lam * np.eye(len(tr)), Yt)
    return {c: (k(Xn[c][None], A) @ alpha)[0] for c in te}

def cv_choose(X, kind):
    best = (-1, None); tr = H.TRAIN; folds = [tr[i::5] for i in range(5)]
    for lam in (1e-3, 1e-2, 1e-1, 1.0):
        for gam in ((0.5, 1, 2, 4) if kind == "rbf" else (0,)):
            sc = []
            for f in folds:
                p = krr_predict(X, [c for c in tr if c not in f], f, TAU, kind, lam, gam); sc += [cs(p[c], TAU[c]) for c in f]
            if np.mean(sc) > best[0]: best = (np.mean(sc), (lam, gam))
    return best[1]

def score(pred, name, warm=False):
    r = {"cos": round(float(np.mean([cs(pred[c], TAU[c]) for c in H.TEST])), 3),
         "zero-shot acc": round(float(np.mean([H.acc(H.TH0 + pred[c], c) for c in H.TEST])), 3)}
    if warm:
        with Pool(2) as p: s = p.map(E.steps_from, [(c, H.TH0 + pred[c]) for c in H.TEST])
        r["warm-start median steps to 90%"] = float(np.median([h if h is not None else 999 for _, h in s]))
    print(name, r, flush=True); return r

if __name__ == "__main__":
    out = {}
    if sys.argv[1] == "P1":
        G = {c: D[c]["g5"] for c in H.CS}
        with Pool(2) as p: I = dict(p.map(inner, H.CS))
        np.savez("hyper_inner.npz", **{str(c): I[c] for c in H.CS})
        for fname, X in (("grad", G), ("inner", I)):
            Xn = {c: X[c] / np.linalg.norm(X[c]) for c in X}
            nn = {c: TAU[max(H.TRAIN, key=lambda t: Xn[t] @ Xn[c])] for c in H.TEST}
            out[f"{fname}: nearest task in feature space"] = score(nn, f"{fname} NN")
            out[f"{fname}: inner-loop displacement itself (no predictor)"] = score({c: X[c] for c in H.TEST}, f"{fname} raw") if fname == "inner" else None
            for kind in ("linear", "rbf"):
                lam, gam = cv_choose(X, kind); pr = krr_predict(X, H.TRAIN, H.TEST, TAU, kind, lam, gam)
                out[f"{fname}: kernel ridge {kind} (lam {lam}, gamma {gam})"] = score(pr, f"{fname} {kind}", warm=True)
        json.dump(out, open("exp_proper_P1.json", "w"))
    else:
        S1 = {c: np.load(f"hyper_s1/tau_{c}.npy") for c in H.CS}; AVG = {c: (TAU[c] + S1[c]) / 2 for c in H.CS}
        code = lambda c: np.concatenate([np.eye(10)[c // 10], np.eye(10)[c % 10], [1.0]])
        def ridge(tr, Y, lam=1.0):
            F = np.array([code(c) for c in tr]); W = np.linalg.solve(F.T @ F + lam * np.eye(21), F.T @ np.array([Y[c] for c in tr]))
            return {c: code(c) @ W for c in H.CS}
        orc = ridge(H.CS, TAU)
        out["additive ceiling (fit on all 99, scored on the 29)"] = {"cos": round(float(np.mean([cs(orc[c], TAU[c]) for c in H.TEST])), 3)}
        orc2 = ridge(H.CS, AVG)
        out["additive ceiling vs seed-averaged truth"] = {"cos": round(float(np.mean([cs(orc2[c], AVG[c]) for c in H.TEST])), 3)}
        print(out, flush=True)
        rng = np.random.default_rng(0); curve = {}
        for n in (20, 40, 70):
            tr = list(rng.choice(H.TRAIN, n, replace=False)) if n < 70 else H.TRAIN; p = ridge(tr, AVG)
            curve[n] = {"cos vs seed-0 run": round(float(np.mean([cs(p[c], TAU[c]) for c in H.TEST])), 3),
                        "cos vs averaged truth": round(float(np.mean([cs(p[c], AVG[c]) for c in H.TEST])), 3),
                        "zero-shot acc": round(float(np.mean([H.acc(H.TH0 + 1.2 * p[c], c) for c in H.TEST])), 3)}
            print(n, curve[n], flush=True)
        out["trained on seed-averaged directions (alpha 1.2)"] = curve
        json.dump(out, open("exp_proper_P2.json", "w"))
