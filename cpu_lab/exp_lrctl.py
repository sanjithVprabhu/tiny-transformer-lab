"""Can a controller that adjusts step sizes while training (per weight, per tensor, or an RL bandit) reach 90% in fewer steps?
Same task as every benchmark: SFT from pretrained, AdamW, cosine 600 steps, batch 64, stop at 90%, 5 seeds.
Arms:
  lr1e-3 / lr2e-3 / lr4e-3 / lr8e-3   plain AdamW at four learning rates (the fair baseline: a controller must beat the best of these)
  dbd_w    per-WEIGHT step multiplier (delta-bar-delta / Rprop idea): gradient sign agrees with last step -> x1.05, flips -> x0.7, kept in [0.1, 10]
           (weights still travelling get faster; weights that have started wobbling around their target get damped)
  dbd_t    the same per TENSOR, driven by the cosine between this and last step's gradient
  bandit   RL: every 25 steps an epsilon-greedy bandit picks a learning-rate multiplier from {0.5, 1, 2, 4};
           reward = relative drop of a fixed probe batch's loss over that window
"""
import sys, json, numpy as np
from multiprocessing import Pool
import lab, model as M

ARMS = ["lr1e-3", "lr2e-3", "lr4e-3", "lr8e-3", "dbd_w", "dbd_t", "bandit"]

def run(arm, seed, steps=600):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); names = list(P)
    lr = float(arm[2:]) if arm.startswith("lr") else 2e-3
    m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(x) for k, x in P.items()}
    mult = {k: np.ones_like(v) for k, v in P.items()}; tmult = {k: 1.0 for k in names}; gprev = None
    arms_b = [0.5, 1, 2, 4]; Q = np.zeros(4); N = np.zeros(4); cur = 1; brng = np.random.default_rng(seed + 7)
    probe = lab.encode([lab.pool_pairs[i] for i in np.random.default_rng(5).integers(0, 1000, 256)])
    probe_loss = lambda: M.ce_loss(M.forward(P, probe[0])[0], probe[1], probe[2])[0]
    L0 = probe_loss() if arm == "bandit" else None; units = 0.0; picks = []
    for s in range(steps):
        b = lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)])
        logits, c = M.forward(P, b[0]); _, dl, _ = M.ce_loss(logits, b[1], b[2]); G, _ = M.backward(P, c, dl); units += 3
        sc = M.lr_schedule(s, steps, 50) * (arms_b[cur] if arm == "bandit" else 1)
        for k in names:
            if gprev is not None and arm == "dbd_w":
                agree = np.sign(G[k]) == np.sign(gprev[k]); mult[k] = np.clip(np.where(agree, mult[k] * 1.05, mult[k] * 0.7), 0.1, 10)
            if gprev is not None and arm == "dbd_t":
                cs = float((G[k] * gprev[k]).sum() / (np.linalg.norm(G[k]) * np.linalg.norm(gprev[k]) + 1e-12))
                tmult[k] = float(np.clip(tmult[k] * np.exp(0.1 * cs), 0.1, 10))
            m[k] = 0.9 * m[k] + 0.1 * G[k]; v2[k] = 0.99 * v2[k] + 0.01 * G[k] ** 2
            mh = m[k] / (1 - 0.9 ** (s + 1)); vh = v2[k] / (1 - 0.99 ** (s + 1))
            P[k] -= lr * sc * mult[k] * tmult[k] * (mh / (np.sqrt(vh) + 1e-8) + 0.01 * P[k])
        gprev = G
        if arm == "bandit" and (s + 1) % 25 == 0:
            L1 = probe_loss(); units += 4; r = (L0 - L1) / max(L0, 1e-9); N[cur] += 1; Q[cur] += (r - Q[cur]) / N[cur]; L0 = L1
            cur = int(brng.integers(4)) if brng.random() < 0.2 or N.min() == 0 and brng.random() < 0.5 else int(Q.argmax()); picks.append(arms_b[cur])
        if (s + 1) % 25 == 0:
            a = lab.accuracy(P)
            if a >= 0.9: return arm, seed, s + 1, units, a, picks
    return arm, seed, None, units, a, picks

if __name__ == "__main__":
    arms = sys.argv[1].split("|") if len(sys.argv) > 1 else ARMS
    with Pool(2) as p: res = p.starmap(run, [(a, s) for a in arms for s in range(200, 205)])
    out = {}
    for a in arms:
        rs = [r for r in res if r[0] == a]
        out[a] = {"hits": [r[2] for r in rs], "units": [r[3] if r[2] else None for r in rs], "final": [r[4] for r in rs],
                  "median_steps": float(np.median([r[2] or 999 for r in rs])), "picks": [r[5] for r in rs]}
        print(a, {k: out[a][k] for k in ("hits", "median_steps", "final")}, flush=True)
    json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "exp_lrctl.json", "w"), indent=1)
