import json
from multiprocessing import Pool
import exp_complex as C
if __name__ == "__main__":
    with Pool(2) as p: res = p.starmap(C.run, [(False, "pairsq", s, 20000) for s in (0, 1, 2)])
    for r in res: print({k: v for k, v in r.items() if k != "log"}, flush=True)
    json.dump(res, open("exp_complex_ctrl2.json", "w"), indent=1)
