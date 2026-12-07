"""H1 'linear matrix' + 'shadows'.
 a) How linear is the network? Least-squares linear maps (fit on 200 problems, tested on 200 others) from
    - the current token only, - the last 12 tokens (one-hot, by position), - the residual stream after each layer
    to the next token. Token accuracy on answer positions vs the real model.
 b) Patterns in the attention matrices: for each head, the share of attention at each relative offset (query - key);
    is each head mostly a fixed 'look k tokens back' rule?
 c) Shadows: along the training axis (theta0 + t * final displacement in the 2-axis plane), do loss and accuracy
    follow a simple equation of t? Fit a logistic curve to accuracy and polynomials to loss.
"""
import json, numpy as np
import lab, model as M, data as Dt
from exp_axes import unflat, fixed
from tok import PAD

_, ev = Dt.split_pairs()
def enc(pairs): return lab.encode(pairs)
P = lab.load("3_rl"); out = {}

# ---------------- a) linear surrogates
inp, tgt, mask = enc(ev)
logits, c = M.forward(P, inp); sel = mask > 0
model_acc = float((logits.argmax(-1)[sel] == tgt[sel]).mean())
half = np.zeros(len(ev), bool); half[:200] = True
def fit_eval(F):                       # F: (B,T,f) features; least squares onto one-hot targets, train/test split by problem
    Y = np.eye(31)[tgt]; Xtr = F[half][sel[half]]; Ytr = Y[half][sel[half]]
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))]); W = np.linalg.lstsq(Xtr, Ytr, rcond=None)[0]
    Xte = F[~half][sel[~half]]; Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
    return float(((Xte @ W).argmax(-1) == tgt[~half][sel[~half]]).mean())
oh = np.eye(31)[inp]
win = 12; Bn, T = inp.shape
ctx = np.zeros((Bn, T, win * 31))
for j in range(win):
    sh = np.zeros_like(oh); sh[:, j:] = oh[:, : T - j] if j else oh; ctx[:, :, j * 31:(j + 1) * 31] = sh
out["a) token accuracy on answer positions"] = {
    "real model": model_acc,
    "linear map from current token only": fit_eval(oh),
    "linear map from last 12 tokens (one-hot by position)": fit_eval(ctx),
    "linear readout of residual after embedding": fit_eval(c["X0"]),
    "linear readout of residual after layer 1": fit_eval(c["layers"][0]["Xout"]),
    "linear readout of residual after layer 2": fit_eval(c["XL"]),
}
print(out["a) token accuracy on answer positions"], flush=True)

# ---------------- b) attention patterns
pat = {}
qmask = sel                                       # answer positions as queries
for l in range(2):
    A = c["layers"][l]["A"]                       # (B,h,T,T)
    for h in range(A.shape[1]):
        mass = np.zeros(T)
        cnt = 0
        for b in range(Bn):
            for q in np.where(qmask[b])[0]:
                row = A[b, h, q, : q + 1]; mass[: q + 1] += row[::-1]; cnt += 1
        mass /= cnt; top = np.argsort(mass)[::-1][:3]
        sharp = float(np.mean([A[b, h, q].max() for b in range(Bn) for q in np.where(qmask[b])[0]]))
        pat[f"layer {l+1} head {h+1}"] = {"top offsets (k tokens back: share)": {int(k): round(float(mass[k]), 3) for k in top},
                                          "average max attention weight": round(sharp, 3)}
out["b) attention patterns (answer positions)"] = pat
print(json.dumps(pat), flush=True)

# ---------------- c) shadows along the axis
V = np.load("axes_pca.npy"); tr = json.load(open("exp_butterfly_track.json")); c1, c2 = tr[-1]["along_v1"], tr[-1]["along_v2"]
TH0 = lab.flat(lab.load("1_pretrained")); ts = np.linspace(0, 1.2, 25); L, A = [], []
for t in ts:
    Q = unflat(TH0 + t * (c1 * V[0] + c2 * V[1])); L.append(lab.grad(Q, fixed)[0]); A.append(lab.accuracy(Q))
L, A = np.array(L), np.array(A)
best = (1e9, 0, 0, 0)
for top in np.linspace(0.5, 1.0, 11):
    for k in np.linspace(1, 120, 120):
        for t0 in np.linspace(0.5, 1.1, 61):
            f = top / (1 + np.exp(-k * (ts - t0))); e = ((f - A) ** 2).sum()
            if e < best[0]: best = (e, k, t0, top)
r2 = 1 - best[0] / ((A - A.mean()) ** 2).sum()
polys = {}
for d in (2, 4, 6):
    cf = np.polyfit(ts, np.log(L), d); r = 1 - ((np.polyval(cf, ts) - np.log(L)) ** 2).sum() / ((np.log(L) - np.log(L).mean()) ** 2).sum()
    polys[f"log-loss as degree-{d} polynomial of t: R^2"] = round(float(r), 4)
out["c) shadow along the axis"] = {"t": ts.round(3).tolist(), "loss": L.round(4).tolist(), "acc": A.tolist(),
                                   "logistic fit acc = top/(1+exp(-k(t-t0)))": {"k": float(best[1]), "t0": round(float(best[2]), 3), "top": round(float(best[3]), 3), "R^2": round(float(r2), 4)},
                                   **polys}
print(out["c) shadow along the axis"], flush=True)
json.dump(out, open("exp_h_lin.json", "w"))
