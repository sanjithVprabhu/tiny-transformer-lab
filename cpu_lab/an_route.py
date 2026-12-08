"""Do different parts of the combined model belong to different skills?  (uses the per-neuron mixes saved by exp_coef.py)
1. Selectivity: for each neuron, how concentrated its mix is on one skill: max|C_s| / sum|C_s|
   (1/7 = an even blend of all 7, 1 = built from one skill only). Attention vs feed-forward, skill directions vs random ones.
2. Knock-out: in the combined model, remove skill g's contribution from the attention parts only (or the feed-forward parts only)
   and measure every skill. If removing g mostly breaks skill g, that part is divided up by skill."""
import sys, json, numpy as np
import exp_mix7 as X, bench_big as B

S = X.REAL; P0 = B.load("snap_big_pretrained.npz")
part = lambda k: "attn" if k.split(".")[-1] in ("Wq", "Wk", "Wv", "Wo") else "mlp" if k.split(".")[-1] in ("Wg", "Wu", "Wd") else "other"

def build(C, D, drop=None, where=None):
    P = {}
    for k in P0:
        P[k] = P0[k].copy()
        for i, s in enumerate(S):
            if drop == s and part(k) == where: continue
            P[k] = P[k] + C[k][i] * D[s][k]
    B.setnames(P); return P

def selectivity(C):
    out = {}
    for prt in ("attn", "mlp"):
        rows = np.concatenate([np.abs(C[k]).reshape(7, -1).T for k in C if part(k) == prt])
        sel = rows.max(1) / (rows.sum(1) + 1e-12); top = rows.argmax(1)
        out[prt] = {"median": round(float(np.median(sel)), 3), "frac_over_0.5": round(float((sel > 0.5).mean()), 3),
                    "top_skill_share": {S[i]: round(float((top == i).mean()), 3) for i in range(7)}}
    return out

def analyse(seed):
    C = dict(np.load(f"skills/coef_row_{seed}.npz")); D = {s: {k: B.load(f"skills/{s}_{seed}.npz")[k] - P0[k] for k in P0} for s in S}
    r = {"selectivity": selectivity(C)}
    try: r["selectivity_random"] = selectivity(dict(np.load(f"skills/coef_row-random_{seed}.npz")))
    except FileNotFoundError: pass
    r["full"] = {f: X.acc(build(C, D), f) for f in S}
    for where in ("attn", "mlp"):
        M = np.array([[X.acc(build(C, D, g, where), f) for f in S] for g in S])   # row: skill removed, column: skill tested
        drop = np.array([r["full"][f] for f in S])[None, :] - M
        r[f"knockout_{where}"] = M.round(3).tolist()
        r[f"knockout_{where}_summary"] = {"own_skill_drop": round(float(np.diag(drop).mean()), 3),
                                          "other_skills_drop": round(float(drop[~np.eye(7, dtype=bool)].mean()), 3)}
    return seed, r

if __name__ == "__main__":
    from multiprocessing import Pool
    seeds = [int(x) for x in sys.argv[1].split(",")]
    with Pool(2) as p: res = dict(p.map(analyse, seeds))
    for s, r in res.items():
        print(s, r["selectivity"], r.get("selectivity_random", {}).get("attn"), r["full"], r["knockout_attn_summary"], r["knockout_mlp_summary"], flush=True)
    json.dump(res, open("an_route.json", "w"), indent=1)
