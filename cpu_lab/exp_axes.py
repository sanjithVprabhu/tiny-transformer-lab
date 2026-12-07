"""Does the solution live on a few axes? Train SFT from the pretrained model restricted to a d-dim subspace:
   theta = theta0 + A z,  only z (d numbers) is trained (AdamW on z, gradient = A^T g).
 E1 random axes: A = random orthonormal-ish Gaussian columns, d in {10,30,100,300,1000}; plus full (22,624).
 E2 the model's own axes: record a full SFT run, PCA of its displacement theta_t - theta0, then retrain from
    theta0 (different seed) along only the top k principal directions, k in {1,2,5,10,20,50}.
 Metric: accuracy and loss after 600 steps (same schedule as the baseline)."""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M

th0 = lab.flat(lab.load("1_pretrained")); N = th0.size
fixed = lab.encode([lab.pool_pairs[i] for i in range(0, 1000, 8)])
_P0 = lab.load("1_pretrained")
def unflat(v):
    P0 = _P0; out, i = {}, 0
    for k in lab.NAMES: n = P0[k].size; out[k] = v[i:i+n].reshape(P0[k].shape); i += n
    return out

class AdamVec:
    def __init__(self, n, lr): self.m = np.zeros(n); self.v = np.zeros(n); self.t = 0; self.lr = lr
    def step(self, z, g, s):
        self.t += 1; self.m = .9 * self.m + .1 * g; self.v = .99 * self.v + .01 * g * g
        z -= self.lr * s * (self.m / (1 - .9 ** self.t)) / (np.sqrt(self.v / (1 - .99 ** self.t)) + 1e-8)

def train_sub(A, seed, lr, steps=600):
    rng = np.random.default_rng(seed); z = np.zeros(A.shape[1]); o = AdamVec(A.shape[1], lr)
    for s in range(steps):
        P = unflat(th0 + A @ z)
        _, G = lab.grad(P, lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]))
        g = lab.flat(G); n = np.linalg.norm(g); g = g * min(1, 1 / (n + 1e-12))
        o.step(z, A.T @ g, M.lr_schedule(s, steps, 50))
    P = unflat(th0 + A @ z)
    return {"acc": lab.accuracy(P), "loss": round(lab.grad(P, fixed)[0], 4)}

def job_random(a):
    d, seed, lr = a
    A = np.random.default_rng(1000 + seed).standard_normal((N, d)).astype(np.float64) / np.sqrt(N)
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    return ("random", d, seed, lr), train_sub(A, seed, lr)

def record_full(seed=900, steps=600):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3); traj = []
    for s in range(steps):
        _, G = lab.grad(P, lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)]))
        o.step(P, G, M.lr_schedule(s, steps, 50))
        if s % 5 == 4: traj.append(lab.flat(P) - th0)
    X = np.array(traj); U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = (S ** 2) / (S ** 2).sum()
    np.save("axes_pca.npy", Vt[:60]); json.dump({"explained": var[:60].tolist(), "final_acc": lab.accuracy(P),
                                                 "displacement": float(np.linalg.norm(X[-1]))}, open("axes_pca.json", "w"))
    print("PCA explained (top 1,2,5,10,20,50):", [round(float(var[:k].sum()), 4) for k in (1, 2, 5, 10, 20, 50)], flush=True)

def job_pca(a):
    k, seed, lr = a; V = np.load("axes_pca.npy")[:k].T
    return ("pca", k, seed, lr), train_sub(V, seed, lr)

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "record": record_full(); sys.exit()
    if what == "random":
        jobs = [(d, s, lr) for d in (10, 30, 100, 300, 1000) for s in (0, 1) for lr in (0.01, 0.05)]
        fn = job_random
    else:
        jobs = [(k, s, lr) for k in (1, 2, 5, 10, 20, 50) for s in (0, 1) for lr in (0.01, 0.05)]
        fn = job_pca
    with Pool(2) as p: res = p.map(fn, jobs)
    for r in res: print(r, flush=True)
    try: allr = json.load(open("exp_axes.json"))
    except FileNotFoundError: allr = []
    json.dump(allr + [[list(a), b] for a, b in res], open("exp_axes.json", "w"))
