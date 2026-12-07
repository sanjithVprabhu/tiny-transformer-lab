import json, numpy as np, sys
sys.argv = ["x"]
src = open("exp_deep_big.py").read().split("for k in (1, 2, 5):")[0]
exec(src)
LRZ = 0.2; res = {}
for n in (3, 10):
    Vk = Vt[:1].T; r = np.random.default_rng(0); z = np.zeros(1); oa = AdamVec(1, LRZ)
    for s in range(400):
        g = Vk.T @ lab.flat(lab.grad(unflat(TH0 + Vk @ z), bt(r, train_pairs[2200:2200 + n]))[1])
        g *= min(1, 1 / (np.linalg.norm(g) + 1e-12)); oa.step(z, g, M.lr_schedule(s, 400, 50))
    res[f"1 axis, {n} new problems"] = B.accuracy(unflat(TH0 + Vk @ z)); print(n, res, flush=True)
json.dump(res, open("exp_deep_C4_few.json", "w"))
