"""How do the weights of the all-skill model relate to the single-skill models?  (run after exp_skills.py)
 1. cosine between weight updates (update = final - pretrained), incl. the SAME skill trained twice (seed 700 vs 701)
 2. regress the all-skill update on the 7 single-skill updates: is the all-skill model a weighted sum of them?
 3. straight paths between models: add-model -> all-model, add-model(seed 700) -> add-model(701), add -> sort
    (if addition stays solved all along a path, both ends are in one connected 'addition family')
 4. compatibility: start from the f-model, add the g-model's whole update; how much does skill f's loss rise?
    (vs a random direction of the same length)
 5. merges: sum, mean, scaled sum, TIES; accuracy on every skill
 6. merge + repair: continue training on all 7 skills from a merge and count steps until all >= 90%,
    vs the same training from the pretrained start"""
import sys, json, numpy as np
from multiprocessing import Pool
import exp_mix7 as X, bench_big as B, lab, model as M
from exp_skills import train

S = X.REAL; P0 = B.load("snap_big_pretrained.npz"); KEYS = sorted(P0)
flat = lambda P: np.concatenate([P[k].ravel() for k in KEYS])
def unflat(v):
    out, i = {}, 0
    for k in KEYS: n = P0[k].size; out[k] = v[i:i + n].reshape(P0[k].shape).copy(); i += n
    B.setnames(out); return out
w0 = flat(P0); load = lambda n, s: flat(B.load(f"skills/{n}_{s}.npz"))
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
accs = lambda v: {f: X.acc(unflat(v), f) for f in S}
loss = lambda v, f: float(lab.grad(unflat(v), X.HELD_B[f])[0])

def ties(D, k=0.2):
    T = []
    for d in D: t = np.quantile(np.abs(d), 1 - k); T.append(np.where(np.abs(d) >= t, d, 0))
    T = np.array(T); sign = np.sign(T.sum(0)); keep = (np.sign(T) == sign) & (T != 0)
    return (T * keep).sum(0) / np.maximum(keep.sum(0), 1)

def analyse(seed):
    W = {n: load(n, seed) for n in ["all"] + S}; D = {n: W[n] - w0 for n in W}; r = {}
    names = ["all"] + S; r["cos"] = {a: {b: round(cos(D[a], D[b]), 3) for b in names} for a in names}
    other = 701 if seed == 700 else 700
    r["cos_same_skill_other_seed"] = {n: round(cos(D[n], load(n, other) - w0), 3) for n in names}
    r["norms"] = {n: round(float(np.linalg.norm(D[n])), 3) for n in names}
    A = np.array([D[f] for f in S]).T; c, *_ = np.linalg.lstsq(A, D["all"], rcond=None); fit = A @ c
    r["regress"] = {"coef": dict(zip(S, np.round(c, 3).tolist())), "R2": round(1 - float(((D["all"] - fit) ** 2).sum() / (D["all"] ** 2).sum()), 3),
                    "acc_of_fit": accs(w0 + fit)}
    paths = {"add->all": (W["add"], W["all"]), "add->add(other seed)": (W["add"], load("add", other)), "add->sort": (W["add"], W["sort"]),
             "sort->all": (W["sort"], W["all"]), "all->all(other seed)": (W["all"], load("all", other))}
    r["paths"] = {}
    for k, (a, b) in paths.items():
        r["paths"][k] = [{"alpha": al, "acc": {f: X.acc(unflat((1 - al) * a + al * b), f) for f in (["add", "sort"] if "all" not in k or "sort" in k else ["add", "sort", "reverse"])}}
                         for al in (0, 0.25, 0.5, 0.75, 1)]
    rng = np.random.default_rng(seed); r["compat"] = {}
    for f in S:
        base = loss(W[f], f); row = {}
        for g in S:
            if g == f: continue
            rnd = rng.standard_normal(w0.size); rnd *= np.linalg.norm(D[g]) / np.linalg.norm(rnd)
            row[g] = {"loss_rise": round(loss(W[f] + D[g], f) - base, 3), "random_same_length": round(loss(W[f] + rnd, f) - base, 3),
                      "acc_f_after": X.acc(unflat(W[f] + D[g]), f)}
        r["compat"][f] = {"base_loss": round(base, 3), "others": row}
    Ds = [D[f] for f in S]; merges = {"sum": sum(Ds), "mean": sum(Ds) / 7, "ties": ties(Ds)}
    for lam in (0.3, 0.5, 0.7): merges[f"sum x{lam}"] = lam * sum(Ds)
    r["merges"] = {k: accs(w0 + v) for k, v in merges.items()}
    best = max(merges, key=lambda k: np.mean(list(r["merges"][k].values()))); r["best_merge"] = best
    np.save(f"skills/merge_best_{seed}.npy", w0 + merges[best]); np.save(f"skills/merge_mean_{seed}.npy", w0 + merges["mean"])
    return seed, r

def repair(start, seed):
    if start == "pretrained": P = B.load("snap_big_pretrained.npz")
    elif start == "add-model": P = B.load(f"skills/add_{seed}.npz")
    else: P = unflat(np.load(f"skills/merge_{start}_{seed}.npy"))
    _, hit = train("all", seed + 50, P=P, steps=2000, stop=True); return start, seed, hit

if __name__ == "__main__":
    with Pool(2) as p:
        res = dict(p.map(analyse, [700, 701]))
    json.dump(res, open("an_skills.json", "w"), indent=1, default=float); print("analysis done", flush=True)
    with Pool(2) as p:
        rep = p.starmap(repair, [(st, s) for st in ("pretrained", "best", "mean", "add-model") for s in (700, 701)])
    json.dump(rep, open("an_skills_repair.json", "w"), indent=1); print(rep, flush=True)
