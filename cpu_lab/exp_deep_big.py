"""C4: is the bigger model's training path also 1-2 dimensional, and do its axes transfer to new problems?"""
import json, numpy as np
import bench_big as B
import lab, model as M, data as Dt

P0 = B.load("snap_big_pretrained.npz"); TH0 = lab.flat(P0)
def unflat(v):
    out, i = {}, 0
    for k in lab.NAMES: n = P0[k].size; out[k] = v[i:i+n].reshape(P0[k].shape); i += n
    return out
train_pairs, _ = Dt.split_pairs()
bt = lambda rng, pool: lab.encode([pool[i] for i in rng.integers(0, len(pool), 64)])

rng = np.random.default_rng(910); P = {k: v.copy() for k, v in P0.items()}; o = M.AdamW(P, 2e-3); path = []
for s in range(300):
    _, G = lab.grad(P, bt(rng, lab.pool_pairs)); o.step(P, G, M.lr_schedule(s, 300, 50))
    if s % 5 == 4: path.append(lab.flat(P) - TH0)
X = np.array(path); U, S, Vt = np.linalg.svd(X, full_matrices=False); var = S ** 2 / (S ** 2).sum()
out = {"params": int(TH0.size), "full SFT acc": B.accuracy(P),
       "explained top 1,2,5,10": [round(float(var[:k].sum()), 4) for k in (1, 2, 5, 10)]}
out["final displacement along axes 1,2"] = [round(float(X[-1] @ Vt[0]), 2), round(float(X[-1] @ Vt[1]), 2)]
print(out, flush=True)
LRZ = 0.2
class AdamVec:
    def __init__(s, n, lr): s.m = np.zeros(n); s.v = np.zeros(n); s.t = 0; s.lr = lr
    def step(s, z, g, f):
        s.t += 1; s.m = .9 * s.m + .1 * g; s.v = .99 * s.v + .01 * g * g
        z -= s.lr * f * (s.m / (1 - .9 ** s.t)) / (np.sqrt(s.v / (1 - .99 ** s.t)) + 1e-8)
for k in (1, 2, 5):
    Vk = Vt[:k].T; r = np.random.default_rng(0); z = np.zeros(k); oa = AdamVec(k, LRZ)
    for s in range(600):
        g = Vk.T @ lab.flat(lab.grad(unflat(TH0 + Vk @ z), bt(r, train_pairs[2200:3200]))[1])
        g *= min(1, 1 / (np.linalg.norm(g) + 1e-12)); oa.step(z, g, M.lr_schedule(s, 600, 50))
    out[f"{k} axes, new problems: acc"] = B.accuracy(unflat(TH0 + Vk @ z)); print(k, out[f"{k} axes, new problems: acc"], flush=True)
json.dump(out, open("exp_deep_C4b.json", "w"))
