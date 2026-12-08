"""Record every weight's full path through fine-tuning (SFT from pretrained), every 5 steps.
Arms: 'cos' = the normal cosine schedule (learning rate falls to 0, which forces settling),
      'const' = constant learning rate after warm-up (so any settling is the loss's doing, not the schedule's)."""
import sys, numpy as np
from multiprocessing import Pool
import lab, model as M

def adam_run(seed, sched, steps=600, lr=2e-3, every=5):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); names = list(P)
    m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(x) for k, x in P.items()}
    traj, acc, loss = [], [], []
    snap = lambda: np.concatenate([P[k].ravel() for k in names]).astype(np.float32)
    traj.append(snap())
    for s in range(steps):
        b = lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)])
        logits, c = M.forward(P, b[0]); L, dl, _ = M.ce_loss(logits, b[1], b[2]); G, _ = M.backward(P, c, dl)
        sc = M.lr_schedule(s, steps, 50) if sched == "cos" else min(1.0, (s + 1) / 50)
        for k in names:
            m[k] = 0.9 * m[k] + 0.1 * G[k]; v2[k] = 0.99 * v2[k] + 0.01 * G[k] ** 2
            mh = m[k] / (1 - 0.9 ** (s + 1)); vh = v2[k] / (1 - 0.99 ** (s + 1))
            P[k] -= lr * sc * (mh / (np.sqrt(vh) + 1e-8) + 0.01 * P[k])
        loss.append(L)
        if (s + 1) % every == 0: traj.append(snap())
        if (s + 1) % 25 == 0: acc.append(lab.accuracy(P))
    sizes = [P[k].size for k in names]
    np.savez_compressed(f"wtraj_{sched}_{seed}.npz" if lr == 2e-3 else f"wtraj_{sched}_{seed}_lr{lr}.npz", traj=np.array(traj), acc=np.array(acc), loss=np.array(loss),
                        names=np.array(names), sizes=np.array(sizes), v=np.concatenate([v2[k].ravel() for k in names]))
    return sched, seed, acc[-1]

if __name__ == "__main__":
    jobs = [(s, a) for a in ("cos", "const") for s in (300, 301, 302)]
    with Pool(2) as p:
        for r in p.starmap(adam_run, jobs): print(r, flush=True)
