import json, numpy as np, exp_flavour_schedule as X
res = {}
for method in ["random", "interaction"]:
    for seed in range(3, 13):
        r = X.run(method, seed)
        res[f"{method}_{seed}"] = r
        hit = next((c["step"] for c in r["curve"] if c["acc"] >= 0.9), None)
        print(method, seed, "reached 90% at", hit, "final", r["curve"][-1]["acc"], flush=True)
json.dump(res, open("exp_flavour_many.json", "w"))
