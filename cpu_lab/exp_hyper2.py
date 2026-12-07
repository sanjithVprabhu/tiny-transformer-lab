"""Follow-ups on the task-code hypernetwork.
 E1 learning curve : train the predictor on 10 / 20 / 40 / 70 tasks -> cosine and zero-shot accuracy on the 29 held-out tasks
 E3 noise ceiling  : the SAME task trained with another data order: how similar are the two directions? Does each work?
 E4 warm start     : start normal training from theta0 + predicted direction; steps to 90% vs from theta0 (check every 5 steps)
 E5 calibration    : scale the predicted displacement by alpha (ridge shrinks it) -> zero-shot accuracy
"""
import json, numpy as np
from multiprocessing import Pool
import lab, model as M
import exp_hyper as H

D = {c: np.load(f"hyper/task_{c}.npz") for c in H.CS}
code = lambda c: np.concatenate([np.eye(10)[c // 10], np.eye(10)[c % 10], [1.0]])
cs = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
def fit(train_cs, lam=1.0):
    F = np.array([code(c) for c in train_cs]); Y = np.array([D[c]["tau"] for c in train_cs])
    W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Y); return lambda c: code(c) @ W

def steps_from(a):
    c, start = a; rng = np.random.default_rng(0); P = H.unflat(start.copy()); o = M.AdamW(P, 2e-3)
    if H.acc(lab.flat(P), c) >= 0.9: return a[0], 0
    for s in range(300):
        _, G = lab.grad(P, H.enc(H.items(c, [H.AS[i] for i in rng.integers(0, 90, 64)]))); o.step(P, G, M.lr_schedule(s, 300, 30))
        if (s + 1) % 5 == 0 and H.acc(lab.flat(P), c) >= 0.9: return a[0], s + 1
    return a[0], None

def seed1(c):
    rng = np.random.default_rng(1); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3)
    for s in range(300):
        _, G = lab.grad(P, H.enc(H.items(c, [H.AS[i] for i in rng.integers(0, 90, 64)]))); o.step(P, G, M.lr_schedule(s, 300, 30))
    return c, lab.flat(P) - H.TH0

if __name__ == "__main__":
    out = {}; rng = np.random.default_rng(0)
    curve = {}
    for n in (10, 20, 40, 70):
        tr = list(rng.choice(H.TRAIN, n, replace=False)) if n < 70 else H.TRAIN; f = fit(tr)
        curve[n] = {"cos": round(float(np.mean([cs(f(c), D[c]["tau"]) for c in H.TEST])), 3),
                    "zero-shot acc": round(float(np.mean([H.acc(H.TH0 + f(c), c) for c in H.TEST])), 3)}
        print("E1", n, curve[n], flush=True)
    out["E1 learning curve (tasks used to train the predictor)"] = curve
    f = fit(H.TRAIN)
    cal = {}
    for al in (0.8, 1.0, 1.2, 1.5, 2.0):
        cal[al] = round(float(np.mean([H.acc(H.TH0 + al * f(c), c) for c in H.TEST])), 3); print("E5", al, cal[al], flush=True)
    out["E5 zero-shot acc vs scale alpha"] = cal
    with Pool(2) as p: S1 = dict(p.map(seed1, H.TEST[:10]))
    out["E3 same task, other data order"] = {
        "cos between the two runs' directions": round(float(np.mean([cs(S1[c], D[c]["tau"]) for c in S1])), 3),
        "zero-shot acc of the other run's direction": round(float(np.mean([H.acc(H.TH0 + S1[c], c) for c in S1])), 3),
        "cos of predictor with run 2 / with average of runs": [round(float(np.mean([cs(f(c), S1[c]) for c in S1])), 3),
                                                               round(float(np.mean([cs(f(c), (S1[c] + D[c]["tau"]) / 2) for c in S1])), 3)]}
    print("E3", out["E3 same task, other data order"], flush=True)
    best = max(cal, key=cal.get)
    jobs = [(c, H.TH0) for c in H.TEST] + [(c, H.TH0 + best * f(c)) for c in H.TEST]
    with Pool(2) as p: r = p.map(steps_from, jobs)
    a0 = [h for (c, h) in r[:len(H.TEST)]]; a1 = [h for (c, h) in r[len(H.TEST):]]
    med = lambda v: float(np.median([x if x is not None else 999 for x in v]))
    out["E4 steps to 90%"] = {"from pretrained": {"median": med(a0), "all": a0}, f"from pretrained + predicted direction (alpha {best})": {"median": med(a1), "all": a1}}
    print("E4", out["E4 steps to 90%"], flush=True)
    json.dump(out, open("exp_hyper2.json", "w"), default=str)
