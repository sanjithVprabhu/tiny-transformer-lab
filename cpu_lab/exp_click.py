"""Is there an early signal that the click (the accuracy jump) is coming?
Runs: constant LR (after warm-up) at 1.5e-3, 2e-3 (existing), 3e-3, 5e-3; seeds 300-302; paths recorded every 5 steps.
Click time t_c = first check (every 25 steps) with accuracy >= 50%.
Signals, computed every 25 steps from the saved weights on a fixed probe batch:
  loss        training loss on the probe batch
  speed       how far the weights moved in the last 25 steps
  consistency cosine between the last two 25-step moves (are they heading the same way?)
  attn_ent    mean attention entropy (how spread out attention is; falls when heads lock onto specific tokens)
  gnorm       gradient size on the probe batch
  wout_move   how far the output layer moved in the last 25 steps
For each signal: the step of its biggest change, and whether that step tracks t_c across runs (correlation, lead time)."""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M
from exp_weights import adam_run
from an_weights import unflat

def record(seed, lr):
    import os
    fn = f"wtraj_const_{seed}.npz" if lr == 2e-3 else f"wtraj_const_{seed}_lr{lr}.npz"
    if not os.path.exists(fn): adam_run(seed, "const", lr=lr)
    return fn

def signals(fn):
    f = np.load(fn); T = f["traj"]; names, sizes = list(f["names"]), list(f["sizes"]); ref = lab.load("1_pretrained"); acc = f["acc"]
    b = lab.encode(lab.pool_pairs[:128]); off = np.cumsum([0] + sizes); wo = names.index("Wout"); wsl = slice(off[wo], off[wo + 1])
    out = {k: [] for k in ("loss", "speed", "consistency", "attn_ent", "gnorm", "wout_move")}
    for i in range(5, len(T), 5):                     # every 25 steps
        P = unflat(T[i], names, sizes, ref); lo, c = M.forward(P, b[0]); L, dl, _ = M.ce_loss(lo, b[1], b[2]); G, _ = M.backward(P, c, dl)
        A = np.concatenate([l["A"].ravel().reshape(-1, l["A"].shape[-1]) for l in c["layers"]])
        out["loss"].append(float(L)); out["gnorm"].append(float(np.sqrt(sum((g ** 2).sum() for g in G.values()))))
        out["attn_ent"].append(float(np.mean(-(A * np.log(A + 1e-12)).sum(-1))))
        d1 = T[i] - T[i - 5]; out["speed"].append(float(np.linalg.norm(d1))); out["wout_move"].append(float(np.linalg.norm(d1[wsl])))
        d0 = T[i - 5] - T[i - 10] if i >= 10 else d1; out["consistency"].append(float(d1 @ d0 / (np.linalg.norm(d1) * np.linalg.norm(d0) + 1e-12)))
    tc = next(((k + 1) * 25 for k, a in enumerate(acc) if a >= 0.5), None)
    return fn, tc, out, acc.tolist()

if __name__ == "__main__":
    runs = [(s, lr) for lr in (1.5e-3, 2e-3, 3e-3, 5e-3) for s in (300, 301, 302)]
    with Pool(2) as p:
        fns = p.starmap(record, runs); res = p.map(signals, fns)
    json.dump(res, open("exp_click.json", "w")); print("done", [(r[0], r[1]) for r in res], flush=True)
