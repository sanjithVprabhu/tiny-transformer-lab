import json, numpy as np
from multiprocessing import Pool
import lab, exp_suite as X
SETS = {"attention only": X.keys("Wq","Wk","Wv","Wo","g1"), "MLP only": X.keys("Wg","Wu","Wd","g2"),
        "layer 1 only": X.keys("g1","Wq","Wk","Wv","Wo","g2","Wg","Wu","Wd",layers=(0,)),
        "layer 2 only": X.keys("g1","Wq","Wk","Wv","Wo","g2","Wg","Wu","Wd",layers=(1,)),
        "embeddings + output only": {"E","Wout","gf"}}
def job(a):
    n, s = a; r = lab.train(s, trainable=SETS[n], every=100, stop=2.0)
    return n, s, r["curve"][-1][1], max(c[1] for c in r["curve"])
if __name__ == "__main__":
    with Pool(2) as p: res = p.map(job, [(n, s) for n in SETS for s in (200, 201, 202)])
    out = {}
    for n in SETS:
        f = [r[2] for r in res if r[0] == n]; out[n] = {"final_acc": f, "mean": round(float(np.mean(f)), 3)}
        print(n, out[n])
    json.dump(out, open("exp_A3_acc.json", "w"), indent=1)
