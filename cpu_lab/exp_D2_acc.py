import json, numpy as np
from multiprocessing import Pool
import lab
def job(a):
    kind, s = a
    r = lab.train(s, pool=lab.pool_pairs[:100], teacher=lab.load("3_rl") if kind == "distill" else None, every=100, stop=2.0)
    return kind, s, r["curve"][-1][1]
if __name__ == "__main__":
    with Pool(2) as p: res = p.map(job, [(k, s) for k in ("one-hot", "distill") for s in (200, 201, 202, 203)])
    out = {k: [r[2] for r in res if r[0] == k] for k in ("one-hot", "distill")}
    print(out); json.dump(out, open("exp_D2_acc.json", "w"))
