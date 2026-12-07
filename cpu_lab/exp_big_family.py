"""Bigger model (168k) + a less regular task family: f(a) = (m * a + c) mod 100 for m in {3, 7, 9, 11, 13},
c in 20 values -> 100 tasks (outputs look scrambled: 47 -> 41 for m=3, c=0). Train each alone (300 steps), hold out 30,
predict directions from the task code (one-hot m + one-hot of c's digits), score zero-shot accuracy and warm-start steps.
  python3 exp_big_family.py one       -> timing / learnability of one task
  python3 exp_big_family.py train a,b -> train tasks with index range a..b
  python3 exp_big_family.py eval
"""
import json, sys, time, numpy as np
import bench_big as B
import lab, model as M
from multiprocessing import Pool
from exp_flavour_schedule import tok
from tok import PAD, EOS

P0 = B.load("snap_big_pretrained.npz"); TH0 = lab.flat(P0)
def unflat(v):
    out, i = {}, 0
    for k in lab.NAMES: n = P0[k].size; out[k] = v[i:i+n].reshape(P0[k].shape); i += n
    return out
MS = [3, 7, 9, 11, 13]; CS = list(range(2, 100, 5)); TASKS = [(m, c) for m in MS for c in CS]
rng0 = np.random.default_rng(0); TEST = sorted(rng0.choice(len(TASKS), 30, replace=False).tolist()); TRAIN = [i for i in range(100) if i not in TEST]
AS = list(range(10, 100)); PR = np.array([tok.encode(f"{a}=", bos=True) for a in AS])
def f(t, a): m, c = TASKS[t]; return "%02d" % ((m * a + c) % 100)
def enc(t, As):
    seqs = [tok.encode(f"{a}=", bos=True) + tok.encode(f(t, a), eos=True) for a in As]
    arr = np.array(seqs); inp, tgt = arr[:, :-1], arr[:, 1:]; m = np.ones(tgt.shape); m[:, :2] = 0
    return inp, tgt, m
def acc(th, t):
    out = M.generate(unflat(th), PR, max_new=4, eos=EOS); ok = 0
    for a, row in zip(AS, out): row = list(row); ok += tok.decode(row[: row.index(EOS)] if EOS in row else row) == f(t, a)
    return ok / len(AS)
def train(t, steps=300, start=None, check=False):
    rng = np.random.default_rng(0); P = unflat((start if start is not None else TH0).copy()); o = M.AdamW(P, 2e-3)
    if check and acc(lab.flat(P), t) >= 0.9: return t, 0
    for s in range(steps):
        _, G = lab.grad(P, enc(t, [AS[i] for i in rng.integers(0, 90, 64)])); o.step(P, G, M.lr_schedule(s, steps, 30))
        if check and (s + 1) % 5 == 0 and acc(lab.flat(P), t) >= 0.9: return t, s + 1
    return (t, None) if check else (t, lab.flat(P) - TH0)

if __name__ == "__main__":
    if sys.argv[1] == "one":
        t0 = time.time(); _, tau = train(0); print("time", round(time.time() - t0, 1), "acc", acc(TH0 + tau, 0), "steps", train(0, check=True)[1]); sys.exit()
    if sys.argv[1] == "train":
        a, b = map(int, sys.argv[2].split(","))
        with Pool(2) as p: R = p.map(train, range(a, b))
        for t, tau in R: np.save(f"bigfam/tau_{t}.npy", tau)
        print("trained", a, b, flush=True); sys.exit()
    TAU = {t: np.load(f"bigfam/tau_{t}.npy") for t in range(100)}
    cs = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    code = lambda t: np.concatenate([np.eye(5)[MS.index(TASKS[t][0])], np.eye(10)[TASKS[t][1] // 10], np.eye(10)[TASKS[t][1] % 10], [1.0]])
    F = np.array([code(t) for t in TRAIN]); Y = np.array([TAU[t] for t in TRAIN])
    W = np.linalg.solve(F.T @ F + np.eye(F.shape[1]), F.T @ Y); pred = {t: code(t) @ W for t in TEST}
    mu = Y.mean(0)
    same_m = {t: np.mean([TAU[u] for u in TRAIN if TASKS[u][0] == TASKS[t][0]], 0) for t in TEST}
    out = {"single-task acc (mean over all 100)": round(float(np.mean([acc(TH0 + TAU[t], t) for t in range(0, 100, 10)])), 3)}
    for name, P in (("mean of all tasks", {t: mu for t in TEST}), ("mean of tasks with the same m", same_m), ("task-code hypernetwork", pred)):
        best = max((0.8, 1.0, 1.2, 1.5), key=lambda al: np.mean([acc(TH0 + al * P[t], t) for t in TEST[:8]]))
        r = {"cos": round(float(np.mean([cs(P[t], TAU[t]) for t in TEST])), 3), "alpha": best,
             "zero-shot acc": round(float(np.mean([acc(TH0 + best * P[t], t) for t in TEST])), 3)}
        with Pool(2) as p: s = p.starmap(train, [(t, 300, TH0 + best * P[t], True) for t in TEST])
        r["warm-start median steps to 90%"] = float(np.median([h if h is not None else 999 for _, h in s])); out[name] = r; print(name, r, flush=True)
    with Pool(2) as p: s0 = p.starmap(train, [(t, 300, None, True) for t in TEST])
    out["from pretrained: median steps to 90%"] = float(np.median([h if h is not None else 999 for _, h in s0])); print(out, flush=True)
    json.dump(out, open("exp_big_family.json", "w"))
