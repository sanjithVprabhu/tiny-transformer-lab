"""Analyse each weight's path (from exp_weights.py) and look for a shared system underneath."""
import json, sys, numpy as np
import lab, model as M

EVERY = 5
def unflat(vec, names, sizes, ref):
    out, i = {}, 0
    for n, s in zip(names, sizes): out[n] = vec[i:i + s].reshape(ref[n].shape).astype(np.float64); i += s
    return out

def group_of(n):
    if "." not in n: return n
    l, t = n.split("."); return t

def per_weight(traj, target):
    w0 = traj[0]; d = target - w0; mov = np.abs(d) > np.quantile(np.abs(d), 0.5)   # the half of weights that moved most
    p = (traj[:, mov] - w0[mov]) / d[mov]                       # progress: 0 at start, 1 at the end value
    inb = np.abs(p - 1) < 0.1
    T = len(traj); hit = np.where(inb.any(0), inb.argmax(0), T)
    last_out = T - 1 - np.argmax(~inb[::-1], 0); settle = np.where(inb[-1], last_out + 1, T)
    reent = (np.diff(inb.astype(int), axis=0) == 1).sum(0)        # times it entered the band (>1 = came close, left, came back)
    overs = p.max(0) - 1
    dw = np.diff(traj[:, mov], axis=0); rev = (np.diff(np.sign(dw), axis=0) != 0).sum(0)
    straight = np.abs(d[mov]) / (np.abs(dw).sum(0) + 1e-12)
    return mov, dict(hit=hit * EVERY, settle=settle * EVERY, reenter=reent, overshoot=overs, reversals=rev, straight=straight)

def diag_hessian(P, n=24, eps=1e-3):
    b = lab.encode(lab.pool_pairs[:256]); names = list(P); rng = np.random.default_rng(0)
    def g(Q):
        lo, c = M.forward(Q, b[0]); _, dl, _ = M.ce_loss(lo, b[1], b[2]); G, _ = M.backward(Q, c, dl)
        return np.concatenate([G[k].ravel() for k in names])
    flatP = np.concatenate([P[k].ravel() for k in names]); sizes = [P[k].size for k in names]; acc = np.zeros_like(flatP)
    for _ in range(n):
        v = rng.choice([-1.0, 1.0], flatP.size)
        hv = (g(unflat(flatP + eps * v, names, sizes, P)) - g(unflat(flatP - eps * v, names, sizes, P))) / (2 * eps); acc += v * hv
    return acc / n

def dmd_predict(traj, upto, k=8):
    """Fit a linear system z_{t+1} = A z_t + c in the top-k directions of the path seen so far; run it forward to its fixed point."""
    X = traj[:upto + 1].astype(np.float64); mu = X[-1]; U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    B = Vt[:k]; Z = (X - mu) @ B.T; Z0, Z1 = Z[:-1], Z[1:]
    A1 = np.c_[Z0, np.ones(len(Z0))]; coef, *_ = np.linalg.lstsq(A1, Z1, rcond=None); A, c = coef[:k].T, coef[k]
    ev = np.linalg.eigvals(A)
    try: zstar = np.linalg.solve(np.eye(k) - A, c) if np.abs(ev).max() < 1 else None
    except np.linalg.LinAlgError: zstar = None
    return (mu + zstar @ B if zstar is not None else None), ev

if __name__ == "__main__":
    out = {}; ref = lab.load("1_pretrained")
    for sched in ("cos", "const"):
        for seed in (300, 301, 302):
            f = np.load(f"wtraj_{sched}_{seed}.npz"); traj = f["traj"]; names = list(f["names"]); sizes = list(f["sizes"])
            target = traj[-1] if sched == "cos" else traj[-10:].mean(0)
            mov, st = per_weight(traj, target); acc = f["acc"]
            grp = np.concatenate([[group_of(n)] * s for n, s in zip(names, sizes)])[mov]
            lay = np.concatenate([[n.split(".")[0] if "." in n else "top"] * s for n, s in zip(names, sizes)])[mov]
            T = len(traj) * EVERY; r = {"final_acc": acc[-1].item(), "acc_curve": acc.tolist()}
            jump = next(((i + 1) * 25 for i, a in enumerate(acc) if a >= 0.5), None); r["acc50_step"] = jump
            r["settled_by_end_frac"] = float((st["settle"] < T).mean())
            r["median"] = {k: float(np.median(v)) for k, v in st.items()}
            r["frac_reenter"] = float((st["reenter"] > 1).mean()); r["frac_overshoot10"] = float((st["overshoot"] > 0.1).mean())
            r["settled_curve"] = [float((st["settle"] <= t).mean()) for t in range(25, T + 1, 25)]
            r["hit_curve"] = [float((st["hit"] <= t).mean()) for t in range(25, T + 1, 25)]
            r["by_group"] = {g: {"n": int((grp == g).sum()), "hit": float(np.median(st["hit"][grp == g])), "settle": float(np.median(st["settle"][grp == g])),
                                 "reenter": float((st["reenter"][grp == g] > 1).mean())} for g in np.unique(grp)}
            r["by_layer"] = {g: {"hit": float(np.median(st["hit"][lay == g])), "settle": float(np.median(st["settle"][lay == g]))} for g in np.unique(lay)}
            d = np.abs(target - traj[0])[mov]
            r["corr_settle_vs_distance"] = float(np.corrcoef(np.argsort(np.argsort(st["settle"])), np.argsort(np.argsort(d)))[0, 1])
            # shared system: how many directions hold the path, and can a linear system fitted early predict the end?
            X = traj - target; S = np.linalg.svd(X, compute_uv=False); ev = S ** 2 / (S ** 2).sum()
            r["pca_top"] = [float(x) for x in np.cumsum(ev)[:5]]
            if seed == 300:
                P = unflat(target, names, sizes, ref); h = diag_hessian(P)[mov]; vv = f["v"][mov]
                pre = h / (np.sqrt(vv) + 1e-8)
                rk = lambda a: np.argsort(np.argsort(a))
                r["corr_settle_vs_curv"] = float(np.corrcoef(rk(st["settle"]), rk(np.abs(h)))[0, 1])
                r["corr_settle_vs_adam_curv"] = float(np.corrcoef(rk(st["settle"]), rk(np.abs(pre)))[0, 1])
                r["frac_negative_curv"] = float((h < 0).mean())
                preds = {}
                for upto_step in (50, 100, 150, 200, 300, 400):
                    w, eig = dmd_predict(traj, upto_step // EVERY)
                    if w is None: preds[upto_step] = {"acc": None, "eig_max": float(np.abs(eig).max())}; continue
                    err = np.linalg.norm(w - target) / np.linalg.norm(traj[upto_step // EVERY] - target)
                    preds[upto_step] = {"acc": lab.accuracy(unflat(w, names, sizes, ref)), "acc_at_that_point": lab.accuracy(unflat(traj[upto_step // EVERY], names, sizes, ref)),
                                        "dist_ratio": float(err), "eig_abs": sorted([float(abs(e)) for e in eig], reverse=True)}
                r["dmd"] = preds
            out[f"{sched}_{seed}"] = r; print(sched, seed, {k: r[k] for k in ("final_acc", "acc50_step", "median", "frac_reenter", "pca_top")}, flush=True)
    json.dump(out, open("an_weights.json", "w"), indent=1, default=float)
