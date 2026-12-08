"""Search for the all-skill model INSIDE the space spanned by the 7 single-skill models (bigger model).
Weights are w = pretrained + sum_s C[s] * update_s, and only the coefficients C are trained (on the all-skill mix),
with gradient dL/dC[s] = <dL/dw, update_s> restricted to the part each coefficient scales.
  tensor : one coefficient per skill per weight tensor          (7 x 39 = 273 numbers)
  row    : one coefficient per skill per row of each tensor     (7 x rows, ~6% of the model's size)
Compared with: normal all-skill training of all 168k weights from the pretrained start (1600 steps to all >= 90%)."""
import sys, json, numpy as np
from multiprocessing import Pool
import exp_mix7 as X, bench_big as B, lab, model as M

S = X.REAL
def run(gran, seed, steps=2000, lr=0.02, every=100):
    rand = gran.endswith("random")
    P0 = B.load("snap_big_pretrained.npz"); D = {s: {k: B.load(f"skills/{s}_{seed}.npz")[k] - P0[k] for k in P0} for s in S}
    if gran.endswith("random"):   # control: random directions with each skill-update tensor's own size, so only the knobs are the same
        rr = np.random.default_rng(seed + 123)
        D = {s: {k: (lambda r: r * np.linalg.norm(D[s][k]) / (np.linalg.norm(r) + 1e-12))(rr.standard_normal(P0[k].shape)) for k in P0} for s in S}
        gran = gran.replace("-random", "")
    SEL = {"tensor": lambda k: False, "row": lambda k: True,
           "mlp": lambda k: k.split(".")[-1] in ("Wg", "Wu", "Wd"), "attn": lambda k: k.split(".")[-1] in ("Wq", "Wk", "Wv", "Wo"),
           "early": lambda k: k.split(".")[0] in ("0", "1"), "late": lambda k: k.split(".")[0] in ("2", "3"),
           "io": lambda k: k in ("E", "Wout")}[gran]
    shape = lambda k: (P0[k].shape[0],) + (1,) * (P0[k].ndim - 1) if SEL(k) else (1,) * P0[k].ndim
    C = {k: np.full((7,) + shape(k), 0.3) for k in P0}; m = {k: np.zeros_like(v) for k, v in C.items()}; v2 = {k: np.zeros_like(v) for k, v in C.items()}
    ncoef = sum(c.size for c in C.values()); rng = np.random.default_rng(seed + 9); curve = []; hit = None
    def build():
        P = {k: P0[k] + sum(C[k][i] * D[s][k] for i, s in enumerate(S)) for k in P0}; B.setnames(P); return P
    for t in range(steps):
        items = [X.TRAIN[S[i]][rng.integers(3000)] for i in rng.integers(0, 7, 64)]; P = build(); L, G = lab.grad(P, X.enc(items))
        for k in P0:
            ax = tuple(range(1, P0[k].ndim)) if SEL(k) else tuple(range(P0[k].ndim))
            g = np.stack([(G[k] * D[s][k]).sum(axis=ax).reshape(shape(k)) for s in S])
            m[k] = 0.9 * m[k] + 0.1 * g; v2[k] = 0.99 * v2[k] + 0.01 * g * g
            C[k] -= lr * M.lr_schedule(t, steps, 50) * (m[k] / (1 - 0.9 ** (t + 1))) / (np.sqrt(v2[k] / (1 - 0.99 ** (t + 1))) + 1e-8)
        if (t + 1) % every == 0:
            P = build(); a = {f: X.acc(P, f) for f in S}; curve.append((t + 1, round(float(L), 3), a))
            if hit is None and min(a.values()) >= 0.9: hit = t + 1; break
    np.savez(f"skills/coef_{gran + ('-random' if rand else '')}_{seed}.npz", **{k: v for k, v in C.items()})
    return gran + ("-random" if rand else ""), seed, ncoef, hit, curve

if __name__ == "__main__":
    grans = sys.argv[1].split("|") if len(sys.argv) > 1 else ["tensor", "row"]
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [700, 701]
    with Pool(2) as p: res = p.starmap(run, [(g, s) for g in grans for s in seeds])
    for r in res: print(r[0], r[1], "coefficients", r[2], "hit", r[3], "final", r[4][-1], flush=True)
    json.dump(res, open("exp_coef.json" if len(sys.argv) < 2 else "exp_coef_" + sys.argv[1].replace("|", "_") + ("_" + sys.argv[2].replace(",", "-") if len(sys.argv) > 2 else "") + ".json", "w"), indent=1)
