import json, sys
from multiprocessing import Pool
import exp_cglu as C, exp_flavour_schedule as FS
def job(kind, seed, npairs):
    pairs = FS.train_pairs[:npairs] if npairs else None
    return (kind, seed, npairs) + C.run(kind, seed, steps=3000 if not npairs else 6000, every=25, pairs=pairs)[2:]
if __name__ == "__main__":
    np_ = int(sys.argv[1])
    with Pool(2) as p: res = p.starmap(job, [(k, s, np_) for k in ("swiglu", "bilinear", "cglu") for s in range(5)])
    for r in res: print(r[0], r[1], r[2], "hit", r[3], "last", r[4][-1], flush=True)
    json.dump(res, open(f"exp_cglu2_{np_}.json", "w"))
