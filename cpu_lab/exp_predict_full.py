"""Can a task's direction be predicted without training on it?
A family of 9 related tasks: 'add c' for c = 1..9 ("47=" -> "54" for c = 7). Train each task alone from the pretrained
model (same seed and data order), keep its direction tau_c = theta_c - theta0. Hold out c = 3, 6 (interpolation) and
c = 9 (extrapolation); predict their direction from the others with:
  neighbour      : tau of the nearest trained c
  average        : mean of the two neighbours (or the last two, for extrapolation)
  linear model   : tau = alpha + beta * c fitted on the trained tasks (a minimal 'hypernetwork': c -> direction)
  family mean    : mean of all trained tau
Score: cosine with the true direction; accuracy at theta0 + prediction (no training at all); accuracy after fitting
just ONE number (the length along the predicted direction) on 3 examples. Reference: steps a full run needs.
"""
import json, numpy as np
from multiprocessing import Pool
import lab, model as M
from exp_axes import unflat, AdamVec
from exp_flavour_schedule import tok
from tok import PAD, EOS

TH0 = lab.flat(lab.load("1_pretrained")); A_TR = list(range(10, 100, 3)) + list(range(11, 100, 3)); A_TE = list(range(10, 100)); A_TR = A_TE
def items(c, As): return [(f"{a}=", str(a + c)) for a in As]
def enc(it):
    seqs, pls = [], []
    for p, cc in it: pt = tok.encode(p, bos=True); seqs.append(pt + tok.encode(cc, eos=True)); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]; m = (tgt != PAD).astype(float)
    for i, pl in enumerate(pls): m[i, :pl - 1] = 0
    return inp, tgt, m
def acc(P, c):
    it = items(c, A_TE); pr = np.array([tok.encode(p, bos=True) for p, _ in it]); out = M.generate(P, pr, max_new=6, eos=EOS)
    ok = 0
    for (p, cc), row in zip(it, out): row = list(row); ok += tok.decode(row[: row.index(EOS)] if EOS in row else row) == cc
    return ok / len(it)

def train(c, steps=1500):
    rng = np.random.default_rng(0); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3); hit = None
    for s in range(steps):
        _, G = lab.grad(P, enc(items(c, [A_TR[i] for i in rng.integers(0, len(A_TR), 64)]))); o.step(P, G, M.lr_schedule(s, steps, 50))
        if hit is None and (s + 1) % 25 == 0 and acc(P, c) >= 0.9: hit = s + 1
    return c, {"tau": lab.flat(P) - TH0, "acc": acc(P, c), "hit": hit}

def fit_len(c, d, n=3):
    rng = np.random.default_rng(1); ex = items(c, A_TR[:n]); z = np.zeros(1); o = AdamVec(1, 0.05); u = d / np.linalg.norm(d)
    s0 = np.linalg.norm(d)
    for s in range(300):
        g = np.array([u @ lab.flat(lab.grad(unflat(TH0 + (s0 + z[0]) * u), enc(ex))[1])]); g *= min(1, 1 / (np.linalg.norm(g) + 1e-12))
        o.step(z, g, M.lr_schedule(s, 300, 30))
    return acc(unflat(TH0 + (s0 + z[0]) * u), c)

if __name__ == "__main__":
    with Pool(2) as p: R = dict(p.map(train, range(1, 10)))
    tau = {c: R[c]["tau"] for c in R}
    out = {"single-task runs": {c: {"acc": R[c]["acc"], "steps to 90%": R[c]["hit"]} for c in R}}
    cs = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    out["cosine between neighbouring tasks"] = {f"{c} vs {c+1}": round(cs(tau[c], tau[c + 1]), 3) for c in range(1, 9)}
    print(out, flush=True); res = {}
    for h in (3, 6, 9):
        trained = [c for c in range(1, 10) if c not in (3, 6, 9)]
        X = np.array([[1, c] for c in trained]); Y = np.array([tau[c] for c in trained]); coef = np.linalg.lstsq(X, Y, rcond=None)[0]
        nb = min(trained, key=lambda c: abs(c - h))
        preds = {"neighbour": tau[nb],
                 "average of two neighbours": (tau[h - 1] + tau[h + 1]) / 2 if h < 9 else 2 * tau[8] - tau[7],
                 "linear model c -> direction": coef[0] + coef[1] * h,
                 "family mean": Y.mean(0)}
        res[f"held-out c={h}"] = {}
        for name, d in preds.items():
            res[f"held-out c={h}"][name] = {"cosine with true direction": round(cs(d, tau[h]), 3),
                                           "acc with no training": acc(unflat(TH0 + d), h),
                                           "acc after fitting 1 number on 3 examples": fit_len(h, d)}
            print(h, name, res[f"held-out c={h}"][name], flush=True)
    out["predictions"] = res
    json.dump(out, open("exp_predict_full.json", "w"), default=str)
