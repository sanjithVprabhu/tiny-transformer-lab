import numpy as np, sys
from multiprocessing import Pool
import lab, model as M, exp_hyper as H
def tr(c):
    rng = np.random.default_rng(1); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3)
    for s in range(300):
        _, G = lab.grad(P, H.enc(H.items(c, [H.AS[i] for i in rng.integers(0, 90, 64)]))); o.step(P, G, M.lr_schedule(s, 300, 30))
    np.save(f"hyper_s1/tau_{c}.npy", lab.flat(P) - H.TH0); return c
if __name__ == "__main__":
    with Pool(2) as p: p.map(tr, H.CS)
    print("done")
