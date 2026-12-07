import json, sys, numpy as np
from multiprocessing import Pool
import exp_flavour_schedule as X
def job(a):
    m, s = a; r = X.run(m, s, steps=600)
    return f"{m}_{s}", r
if __name__ == "__main__":
    jobs = [(m, s) for s in range(int(sys.argv[2]), int(sys.argv[3])) for m in ["random", "interaction"]]
    with Pool(int(sys.argv[1])) as p: res = dict(p.map(job, jobs))
    json.dump(res, open(f"exp_flavour_big_{sys.argv[2]}.json", "w"))
