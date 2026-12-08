"""Which ingredients of backprop does the model actually need? (+ does the loss's shape matter?)
Task: SFT on worked addition from the pretrained model (the standard benchmark: 600-step cosine, AdamW 2e-3, batch 64),
5 seeds. Metric: steps to 90% accuracy and COMPUTE to 90% (forward pass = 1 unit, full backward = 2 units).
Arms:
  base        normal backprop                                              3 units/step
  lazy2/4     fresh gradient every 2nd / 4th step, reused in between     3/k units/step
  bit1        1-bit gradients: sign(g) x mean|g| per tensor               3 (saves memory/communication, not compute)
  bit4        4-bit gradients: 15 levels per tensor                       3 (same)
  sparse30/10 backward signal dX kept only in its top 30% / 10% entries   1 + 2k units/step (theoretical, sparse kernels)
  fa          feedback alignment: error sent back through fixed random matrices instead of W^T    3
  resid       residual-only backward: each block's parameters get their gradient, but the error passed to earlier
              layers skips the block's own chain (identity path only)                           ~2 units/step
  mse/focal/margin   loss shapes (squared error on probabilities; focal gamma 2; hinge on logit margin 3)  3
"""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M
from model import rmsnorm_back, split_heads, join_heads, rope

UNITS = {"base": 3, "lazy2": 1.5, "lazy4": 0.75, "bit1": 3, "bit4": 3, "sparse30": 1.6, "sparse10": 1.2, "fa": 3, "resid": 2,
         "mse": 3, "focal": 3, "margin": 3}

def sparsify(x, k):
    if k >= 1: return x
    t = np.quantile(np.abs(x), 1 - k); return np.where(np.abs(x) >= t, x, 0.0)

def backward(P, cache, dlogits, mode="base", Bfa=None, k=1.0, cfg=M.CFG):
    D, nh = cfg["D"], cfg["n_heads"]; dh = D // nh; G = {kk: np.zeros_like(v) for kk, v in P.items()}
    flat = lambda a: a.reshape(-1, a.shape[-1]); W = (lambda n: Bfa[n]) if mode == "fa" else (lambda n: P[n])
    G["Wout"] = flat(dlogits).T @ flat(cache["nf"]); dnf = dlogits @ W("Wout")
    dX, G["gf"] = rmsnorm_back(dnf, cache["XL"], P["gf"], cache["rmsf"]); dX = sparsify(dX, k); ang = cache["ang"]
    for l in reversed(range(cfg["n_layers"])):
        c = cache["layers"][l]
        dffn = dX; G[f"{l}.Wd"] = flat(dffn).T @ flat(c["hid"]); dhid = dffn @ W(f"{l}.Wd")
        dsilu = dhid * c["up"]; dup = dhid * c["silu"]; dgate = dsilu * c["sig"] * (1 + c["gate"] * (1 - c["sig"]))
        G[f"{l}.Wg"] = flat(dgate).T @ flat(c["n2"]); G[f"{l}.Wu"] = flat(dup).T @ flat(c["n2"])
        dn2 = dgate @ W(f"{l}.Wg") + dup @ W(f"{l}.Wu")
        dxf, G[f"{l}.g2"] = rmsnorm_back(dn2, c["Xmid"], P[f"{l}.g2"], c["rms2"])
        if mode != "resid": dX = dX + dxf
        dX = sparsify(dX, k)
        dattn = dX; G[f"{l}.Wo"] = flat(dattn).T @ flat(c["O"]); dO = dattn @ W(f"{l}.Wo"); dOh = split_heads(dO, nh)
        dA = dOh @ c["vh"].transpose(0, 1, 3, 2); dv = c["A"].transpose(0, 1, 3, 2) @ dOh
        dS = c["A"] * (dA - np.sum(dA * c["A"], -1, keepdims=True)); draw = dS / np.sqrt(dh)
        dQ = join_heads(rope(draw @ c["kr"], -ang)); dK = join_heads(rope(draw.transpose(0, 1, 3, 2) @ c["qr"], -ang)); dV = join_heads(dv)
        G[f"{l}.Wq"] = flat(dQ).T @ flat(c["n1"]); G[f"{l}.Wk"] = flat(dK).T @ flat(c["n1"]); G[f"{l}.Wv"] = flat(dV).T @ flat(c["n1"])
        dn1 = dQ @ W(f"{l}.Wq") + dK @ W(f"{l}.Wk") + dV @ W(f"{l}.Wv")
        dxa, G[f"{l}.g1"] = rmsnorm_back(dn1, c["Xin"], P[f"{l}.g1"], c["rms1"])
        if mode != "resid": dX = dX + dxa
        dX = sparsify(dX, k)
    np.add.at(G["E"], cache["ids"].ravel(), flat(dX)); return G

def loss_grad(logits, tgt, mask, shape):
    if shape not in ("mse", "focal", "margin"): L, dl, _ = M.ce_loss(logits, tgt, mask); return L, dl
    p = M.softmax(logits); n = max(mask.sum(), 1); y = np.zeros_like(p); np.put_along_axis(y, tgt[..., None], 1.0, -1)
    py = np.take_along_axis(p, tgt[..., None], -1)[..., 0]
    if shape == "mse":
        g = 2 * (p - y); L = ((p - y) ** 2).sum(-1); dl = p * (g - (p * g).sum(-1, keepdims=True))
    elif shape == "focal":
        lp = np.log(py + 1e-30); L = -(1 - py) ** 2 * lp
        dLdp = 2 * (1 - py) * lp - (1 - py) ** 2 / (py + 1e-30); dl = dLdp[..., None] * py[..., None] * (y - p)
    else:
        sy = np.take_along_axis(logits, tgt[..., None], -1)[..., 0]; other = np.where(y > 0, -1e9, logits)
        j = other.argmax(-1); m = sy - np.take_along_axis(other, j[..., None], -1)[..., 0]; L = np.maximum(0, 3 - m)
        act = (m < 3).astype(float); dl = np.zeros_like(p); dl -= y * act[..., None]; np.put_along_axis(dl, j[..., None], act[..., None], -1)
    return float((L * mask).sum() / n), dl * mask[..., None] / n

def quant(G, bits):
    out = {}
    for kk, g in G.items():
        if bits == 1: out[kk] = np.sign(g) * np.abs(g).mean()
        else: s = np.abs(g).max() / 7 + 1e-30; out[kk] = np.clip(np.round(g / s), -7, 7) * s
    return out

def run(arm, seed, steps=600):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3)
    Bfa = {kk: np.random.default_rng(99).standard_normal(v.shape) * v.std() for kk, v in P.items()} if arm == "fa" else None
    k = {"sparse30": 0.3, "sparse10": 0.1}.get(arm, 1.0); lazy = {"lazy2": 2, "lazy4": 4}.get(arm, 1); G = None
    for s in range(steps):
        b = lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)])
        if s % lazy == 0:
            logits, c = M.forward(P, b[0]); _, dl = loss_grad(logits, b[1], b[2], arm)
            mode = "fa" if arm == "fa" else "resid" if arm == "resid" else "base"
            G = backward(P, c, dl, mode, Bfa, k)
            if arm in ("bit1", "bit4"): G = quant(G, 1 if arm == "bit1" else 4)
        o.step(P, {kk: v.copy() for kk, v in G.items()}, M.lr_schedule(s, steps, 50))
        if (s + 1) % 25 == 0:
            a = lab.accuracy(P)
            if a >= 0.9: return arm, seed, s + 1, a
    return arm, seed, None, a

if __name__ == "__main__":
    arms = sys.argv[1].split("|"); seeds = range(200, 205)
    with Pool(2) as p: res = p.starmap(run, [(a, s) for a in arms for s in seeds])
    try: out = json.load(open("bp_round.json"))
    except FileNotFoundError: out = {}
    for a in arms:
        hits = [h for (x, s, h, acc) in res if x == a]; finals = [acc for (x, s, h, acc) in res if x == a]
        ok = [h for h in hits if h]; out[a] = {"hits": hits, "final_acc": finals, "units_per_step": UNITS[a],
             "median_steps": float(np.median([h if h else 999 for h in hits])), "median_compute": float(np.median([h * UNITS[a] if h else 1e9 for h in hits]))}
        print(a, out[a], flush=True)
    json.dump(out, open("bp_round.json", "w"), indent=1)
