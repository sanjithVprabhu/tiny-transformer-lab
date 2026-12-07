"""Can a learned model predict a task's direction precisely enough to skip training?
Family: 99 tasks 'add c mod 100' (c = 1..99): "47=" -> "%02d" % ((47 + c) % 100). Each trained alone from the pretrained model
(300 steps, same data order) -> direction tau_c. 70 tasks train the predictors, 29 (every ~3rd c) are held out.
Predictors of tau for a new task:
  mean        : average training direction
  nearest     : direction of the closest c (circular distance)
  task-code   : ridge regression from the task's digits (one-hot of c's tens digit and units digit) -> direction
                (a tiny hypernetwork: unseen combinations of seen digits)
  few-shot    : ridge regression from the gradient at theta0 on 5 examples of the task -> direction
                (a one-step learned optimizer: no task label, only 5 examples)
  code+shot   : both feature sets together
Directions are predicted as coordinates in the top-K principal subspace of the 70 training directions (K = 60) plus the mean.
Scores on held-out tasks: cosine with the true direction; accuracy on all 90 inputs with NO training; accuracy after fitting
the K subspace coordinates on the same 5 examples (start from the prediction, 150 steps); reference: full training on all 90
inputs, and full training on only those 5 examples.
"""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M
from exp_axes import unflat, AdamVec
from exp_flavour_schedule import tok
from tok import PAD, EOS

TH0 = lab.flat(lab.load("1_pretrained")); AS = list(range(10, 100)); CS = list(range(1, 100))
TEST = [c for c in CS if c % 3 == 0 and c not in (99,)][:29]; TRAIN = [c for c in CS if c not in TEST]
def items(c, As): return [(f"{a}=", "%02d" % ((a + c) % 100)) for a in As]
def enc(it):
    seqs, pls = [], []
    for p, cc in it: pt = tok.encode(p, bos=True); seqs.append(pt + tok.encode(cc, eos=True)); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]; m = (tgt != PAD).astype(float)
    for i, pl in enumerate(pls): m[i, :pl - 1] = 0
    return inp, tgt, m
PR = np.array([tok.encode(f"{a}=", bos=True) for a in AS])
def acc(th, c, As=None):
    As = As or AS; idx = [AS.index(a) for a in As]; out = M.generate(unflat(th), PR[idx], max_new=4, eos=EOS); ok = 0
    for a, row in zip(As, out): row = list(row); ok += tok.decode(row[: row.index(EOS)] if EOS in row else row) == "%02d" % ((a + c) % 100)
    return ok / len(As)
def shots(c): return list(np.random.default_rng(c).choice(AS, 5, replace=False))
def grad_at(th, it): return lab.flat(lab.grad(unflat(th), enc(it))[1])

def train(c, steps=300, As=None):
    As = As or AS; rng = np.random.default_rng(0); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3); hit = None
    for s in range(steps):
        _, G = lab.grad(P, enc(items(c, [As[i] for i in rng.integers(0, len(As), 64)]))); o.step(P, G, M.lr_schedule(s, steps, 30))
        if As is AS and hit is None and (s + 1) % 25 == 0 and acc(lab.flat(P), c) >= 0.9: hit = s + 1
    th = lab.flat(P); return c, {"tau": th - TH0, "acc": acc(th, c), "hit": hit, "g5": grad_at(TH0, items(c, shots(c)))}

def few_fit(c, d0, Bm, steps=150):
    ex = items(c, shots(c)); z = Bm.T @ d0; base = d0 - Bm @ z; o = AdamVec(Bm.shape[1], 0.05)
    for s in range(steps):
        g = Bm.T @ grad_at(TH0 + base + Bm @ z, ex); g *= min(1, 1 / (np.linalg.norm(g) + 1e-12)); o.step(z, g, M.lr_schedule(s, steps, 15))
    return base + Bm @ z

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "train":
        cs = [int(x) for x in sys.argv[2].split(",")]
        with Pool(2) as p: R = p.map(train, cs)
        for c, r in R: np.savez(f"hyper/task_{c}.npz", tau=r["tau"], g5=r["g5"], acc=r["acc"], hit=-1 if r["hit"] is None else r["hit"])
        print("trained", cs, [round(float(r["acc"]), 3) for _, r in R], flush=True); sys.exit()
    D = {c: np.load(f"hyper/task_{c}.npz") for c in CS}
    out = {"single-task: mean acc": float(np.mean([D[c]["acc"] for c in CS])),
           "single-task: median steps to 90%": float(np.median([int(D[c]["hit"]) for c in CS if int(D[c]["hit"]) > 0]))}
    Ytr = np.array([D[c]["tau"] for c in TRAIN]); mu = Ytr.mean(0); U, S, Vt = np.linalg.svd(Ytr - mu, full_matrices=False)
    K = 60; Bm = Vt[:K].T; Ztr = (Ytr - mu) @ Bm
    out["share of training-direction variance in top 10 / 30 / 60 components"] = [round(float((S[:k] ** 2).sum() / (S ** 2).sum()), 3) for k in (10, 30, 60)]
    code = lambda c: np.concatenate([np.eye(10)[c // 10], np.eye(10)[c % 10]])
    G5 = {c: D[c]["g5"] @ Bm for c in CS}
    def ridge(F, lam):
        Ftr = np.array([F(c) for c in TRAIN]); Ftr = np.hstack([Ftr, np.ones((len(Ftr), 1))])
        W = np.linalg.solve(Ftr.T @ Ftr + lam * np.eye(Ftr.shape[1]), Ftr.T @ Ztr)
        return lambda c: mu + Bm @ (np.append(F(c), 1) @ W)
    gs = np.std(np.array([G5[c] for c in TRAIN]), 0) + 1e-12
    preds = {"mean": lambda c: mu,
             "nearest": lambda c: D[min(TRAIN, key=lambda t: min(abs(t - c), 100 - abs(t - c)))]["tau"],
             "task-code": ridge(code, 1.0),
             "few-shot": ridge(lambda c: G5[c] / gs, 10.0),
             "code+shot": ridge(lambda c: np.concatenate([code(c), G5[c] / gs]), 10.0)}
    cs_ = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    res = {n: {"cos": [], "acc_zero_shot": [], "acc_after_5_shot_fit": []} for n in preds}
    for c in TEST:
        t = D[c]["tau"]
        for n, f in preds.items():
            d = f(c); res[n]["cos"].append(cs_(d, t)); res[n]["acc_zero_shot"].append(acc(TH0 + d, c))
            res[n]["acc_after_5_shot_fit"].append(acc(TH0 + few_fit(c, d, Bm), c))
        print(c, {n: (round(res[n]["cos"][-1], 3), round(res[n]["acc_zero_shot"][-1], 2), round(res[n]["acc_after_5_shot_fit"][-1], 2)) for n in preds}, flush=True)
    out["predictors (mean over 29 held-out tasks)"] = {n: {k: round(float(np.mean(v)), 3) for k, v in r.items()} for n, r in res.items()}
    out["true direction inside the 60-dim subspace: cos"] = round(float(np.mean([cs_(mu + Bm @ ((D[c]["tau"] - mu) @ Bm), D[c]["tau"]) for c in TEST])), 3)
    ref = [train(c, 300, shots(c))[1]["acc"] for c in TEST[:8]]
    out["reference: full training on only the 5 examples (8 tasks)"] = round(float(np.mean(ref)), 3)
    out["per task"] = res
    print(json.dumps({k: v for k, v in out.items() if k != "per task"}, indent=1), flush=True)
    json.dump(out, open("exp_hyper.json", "w"))
