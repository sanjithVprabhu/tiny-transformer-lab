"""Skill models on the bigger model (168k params): one model trained on all 7 skills, and 7 models each trained on one skill,
all from the same pretrained start, same optimizer. Saves the final weights for the analysis in an_skills.py.
  all-skill : uniform mix of the 7 skills, 2000-step cosine (the benchmark setting)
  single    : one skill only, 1000-step cosine
Each saved model is tested on all 7 skills."""
import sys, json, os, numpy as np
from multiprocessing import Pool
import exp_mix7 as X, bench_big as B, lab, model as M

def train(name, seed, P=None, steps=None, stop=False, lr=2e-3, every=50):
    skills = X.REAL if name == "all" else [name]; steps = steps or (2000 if name == "all" else 1000)
    P = P if P is not None else B.load("snap_big_pretrained.npz"); rng = np.random.default_rng(seed); o = M.AdamW(P, lr)
    for s in range(steps):
        items = [X.TRAIN[skills[i]][rng.integers(3000)] for i in rng.integers(0, len(skills), 64)]
        _, G = lab.grad(P, X.enc(items)); o.step(P, G, M.lr_schedule(s, steps, 50))
        if stop and (s + 1) % every == 0 and all(X.acc(P, f) >= 0.9 for f in skills): return P, s + 1
    return P, None

def job(name, seed):
    fn = f"skills/{name}_{seed}.npz"
    if not os.path.exists(fn):
        P, _ = train(name, seed); np.savez(fn, **P)
    P = B.load(fn); return name, seed, {f: X.acc(P, f) for f in X.REAL}

if __name__ == "__main__":
    os.makedirs("skills", exist_ok=True); seeds = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [700, 701]
    jobs = [(n, s) for s in seeds for n in ["all"] + X.REAL]
    with Pool(2) as p: res = p.starmap(job, jobs)
    out = {f"{n}_{s}": a for n, s, a in res}
    for k, v in out.items(): print(k, v, flush=True)
    json.dump(out, open("skills_acc.json" if len(sys.argv) < 2 else f"skills_acc_{sys.argv[1]}.json", "w"), indent=1)
