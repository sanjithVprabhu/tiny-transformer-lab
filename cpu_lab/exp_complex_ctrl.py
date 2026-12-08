"""Size controls: a bigger real-square model (more parameters than the complex one) and a smaller complex-square model (fewer than the real one)."""
import json, numpy as np
from multiprocessing import Pool
import exp_complex as C
if __name__ == "__main__":
    jobs = [(False, "square", s, 20000, (72, 144)) for s in (0, 1, 2)] + [(True, "square", s, 20000, (32, 64)) for s in (0, 1, 2)]
    with Pool(2) as p: res = p.starmap(C.run, jobs)
    for r in res: print({k: v for k, v in r.items() if k != "log"}, flush=True)
    json.dump(res, open("exp_complex_ctrl.json", "w"), indent=1)
