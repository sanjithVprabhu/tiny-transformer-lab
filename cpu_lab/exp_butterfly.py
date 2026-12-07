"""Three tests.
 track    : replay the seed-900 SFT run; every 5 steps record position along the final jump axes (v1, v2), how much of the
            recent motion points along v1, the curvature along v1 (v1^T H v1), gradient along v1, step size, accuracy.
 noise    : random kicks to every weight during the stuck phase (steps 50-250), std in {3e-4, 1e-3, 3e-3}; seeds 200-207.
 transfer : reuse 2 axes in new situations: different data; axes from a cheap run (100 problems); a differently
            pretrained model; agreement of v1 between two independent full runs.
"""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M, data as Dt
from exp_axes import unflat, AdamVec, fixed
from exp_flavour_schedule import tok, pre_texts

P0 = lab.load("1_pretrained"); TH0 = lab.flat(P0); V = np.load("axes_pca.npy")
train_pairs, _ = Dt.split_pairs()
batch = lambda rng, pool: lab.encode([pool[i] for i in rng.integers(0, len(pool), 64)])

def track(seed=900, steps=600):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3); v1, v2 = V[0], V[1]
    rows = []; prev = TH0.copy()
    for s in range(steps):
        _, G = lab.grad(P, batch(rng, lab.pool_pairs)); o.step(P, G, M.lr_schedule(s, steps, 50))
        if s % 5 == 4:
            th = lab.flat(P); d = th - TH0; step = th - prev; prev = th
            Lf, Gf = lab.grad(P, fixed); g = lab.flat(Gf); e = 1e-4
            hv = (lab.flat(lab.grad(unflat(th + e * v1), fixed)[1]) - lab.flat(lab.grad(unflat(th - e * v1), fixed)[1])) / (2 * e)
            rows.append(dict(step=s + 1, along_v1=round(float(d @ v1), 3), along_v2=round(float(d @ v2), 3),
                             off_axis=round(float(np.linalg.norm(d - (d @ v1) * v1 - (d @ v2) * v2)), 3),
                             recent_motion_on_v1=round(float(abs(step @ v1) / (np.linalg.norm(step) + 1e-12)), 3),
                             step_size=round(float(np.linalg.norm(step) / 5), 5), curvature_v1=round(float(v1 @ hv), 3),
                             grad_v1=round(float(g @ v1), 4), loss=round(Lf, 4),
                             acc=lab.accuracy(P) if (s + 1) % 10 == 0 else None))
    json.dump(rows, open("exp_butterfly_track.json", "w"))
    for r in rows[::6]: print(r, flush=True)

def noisy(a):
    sigma, seed = a; rng = np.random.default_rng(seed); nr = np.random.default_rng(seed + 77)
    P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3)
    for s in range(600):
        _, G = lab.grad(P, batch(rng, lab.pool_pairs)); o.step(P, G, M.lr_schedule(s, 600, 50))
        if 50 <= s < 250 and sigma > 0:
            for k in P: P[k] += sigma * nr.standard_normal(P[k].shape)
        if (s + 1) % 25 == 0 and lab.accuracy(P) >= 0.9: return a, s + 1
    return a, None

def sub_train(Vk, th_start, pool, seed, lr=0.05, steps=600):
    rng = np.random.default_rng(seed); z = np.zeros(Vk.shape[1]); o = AdamVec(Vk.shape[1], lr)
    for s in range(steps):
        _, G = lab.grad(unflat(th_start + Vk @ z), batch(rng, pool)); g = Vk.T @ lab.flat(G)
        g = g * min(1, 1 / (np.linalg.norm(g) + 1e-12)); o.step(z, g, M.lr_schedule(s, steps, 50))
    Pz = unflat(th_start + Vk @ z); return lab.accuracy(Pz), round(lab.grad(Pz, fixed)[0], 4)

def full_run_axes(seed, pool, k=2, steps=600, P_start=None):
    rng = np.random.default_rng(seed); P = {kk: v.copy() for kk, v in (P_start or lab.load("1_pretrained")).items()}
    th0 = lab.flat(P); o = M.AdamW(P, 2e-3); path = []
    for s in range(steps):
        _, G = lab.grad(P, batch(rng, pool)); o.step(P, G, M.lr_schedule(s, steps, 50))
        if s % 5 == 4: path.append(lab.flat(P) - th0)
    X = np.array(path); return np.linalg.svd(X, full_matrices=False)[2][:k].T, lab.accuracy(P)

def pretrain_small(seed=1, steps=3000):
    rng = np.random.default_rng(seed); P = M.init_params(len(tok.vocab), M.CFG, seed=seed); o = M.AdamW(P, 3e-3)
    for s in range(steps):
        seqs = [tok.encode(pre_texts[i], bos=True, eos=True) for i in rng.integers(0, 50000, 64)]
        T = max(map(len, seqs)); arr = np.zeros((64, T), int)
        for i, q in enumerate(seqs): arr[i, :len(q)] = q
        inp, tgt = arr[:, :-1], arr[:, 1:]; _, G = lab.grad(P, (inp, tgt, (tgt != 0).astype(float)))
        o.step(P, G, M.lr_schedule(s, steps, 100))
    return P

def tjob(name):
    V2 = V[:2].T; other = train_pairs[2200:3200]
    if name == "same axes, different data": return name, [sub_train(V2, TH0, other, s) for s in (0, 1)]
    if name == "random 2 axes (control)":
        R = np.random.default_rng(5).standard_normal((TH0.size, 2)); R /= np.linalg.norm(R, axis=0)
        return name, [sub_train(R, TH0, lab.pool_pairs, s) for s in (0, 1)]
    if name == "axes from cheap run (100 problems)":
        Vc, acc_cheap = full_run_axes(903, lab.pool_pairs[:100])
        return name, {"cheap run acc": acc_cheap, "cos(v1 cheap, v1)": round(float(abs(Vc[:, 0] @ V[0])), 3),
                      "results": [sub_train(Vc, TH0, lab.pool_pairs, s) for s in (0, 1)]}
    if name == "second full run (new data order)":
        Vb, acc_b = full_run_axes(902, lab.pool_pairs)
        return name, {"acc": acc_b, "cos(v1, v1')": round(float(abs(Vb[:, 0] @ V[0])), 3), "cos(v2, v2')": round(float(abs(Vb[:, 1] @ V[1])), 3)}
    if name == "differently pretrained model":
        Q = pretrain_small(); thq = lab.flat(Q)
        Vq, acc_q = full_run_axes(904, lab.pool_pairs, P_start=Q)
        return name, {"its own full SFT acc": acc_q, "cos(v1 own, v1 transferred)": round(float(abs(Vq[:, 0] @ V[0])), 3),
                      "transferred axes": [sub_train(V2, thq, lab.pool_pairs, s) for s in (0, 1)],
                      "its own axes": [sub_train(Vq, thq, lab.pool_pairs, s) for s in (0, 1)]}

if __name__ == "__main__":
    if sys.argv[1] == "track": track()
    elif sys.argv[1] == "noise":
        with Pool(2) as p: res = p.map(noisy, [(sg, s) for sg in (3e-4, 1e-3, 3e-3) for s in range(200, 208)])
        out = {str(sg): [h for (a, h) in res if a[0] == sg] for sg in (3e-4, 1e-3, 3e-3)}
        print(out, flush=True); json.dump(out, open("exp_butterfly_noise.json", "w"))
    else:
        names = ["same axes, different data", "random 2 axes (control)", "axes from cheap run (100 problems)",
                 "second full run (new data order)", "differently pretrained model"]
        with Pool(2) as p: res = dict(p.map(tjob, names))
        for k, v in res.items(): print(k, v, flush=True)
        json.dump(res, open("exp_axes_transfer.json", "w"))
