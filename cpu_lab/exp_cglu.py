"""Complex multiplication inside the real tiny transformer.
The feed-forward block multiplies two projections of the input (gate x up). Three versions, same parameter count:
  swiglu   : silu(gate) * up                      (the model's normal block)
  bilinear : gate * up                            (plain multiplication, no squashing: the fair control)
  cglu     : treat (gate_1, gate_2) and (up_1, up_2) as complex numbers g and u and output g * u
             = (g1 u1 - g2 u2, g1 u2 + g2 u1)    (multiplication that adds angles: rotations compose)
Tasks (from scratch, since the pretrained weights belong to the normal block):
  'sft'  : the worked-addition reasoning task, answer-only loss, scored on 200 unseen problems (teacher-forced exact match
           of the whole worked answer = what greedy generation would produce)"""
import sys, json, numpy as np
from multiprocessing import Pool
import lab, model as M
from model import rmsnorm, rmsnorm_back, rope, rope_angles, split_heads, join_heads, softmax, sigmoid
import exp_flavour_schedule as FS

KIND = "swiglu"
def ffn_f(c, P, l):
    c["gate"] = c["n2"] @ P[f"{l}.Wg"].T; c["up"] = c["n2"] @ P[f"{l}.Wu"].T; g, u = c["gate"], c["up"]
    if KIND == "swiglu": c["sig"] = sigmoid(g); c["silu"] = g * c["sig"]; return c["silu"] * u
    if KIND == "bilinear": return g * u
    h = g.shape[-1] // 2; g1, g2, u1, u2 = g[..., :h], g[..., h:], u[..., :h], u[..., h:]
    return np.concatenate([g1 * u1 - g2 * u2, g1 * u2 + g2 * u1], -1)

def ffn_b(c, dhid):
    g, u = c["gate"], c["up"]
    if KIND == "swiglu":
        dsilu = dhid * u; return dsilu * c["sig"] * (1 + g * (1 - c["sig"])), dhid * c["silu"]
    if KIND == "bilinear": return dhid * u, dhid * g
    h = g.shape[-1] // 2; g1, g2, u1, u2 = g[..., :h], g[..., h:], u[..., :h], u[..., h:]; a, b = dhid[..., :h], dhid[..., h:]
    return (np.concatenate([a * u1 + b * u2, -a * u2 + b * u1], -1), np.concatenate([a * g1 + b * g2, -a * g2 + b * g1], -1))

def forward(P, ids, cfg=M.CFG):
    B, T = ids.shape; D, nh, eps = cfg["D"], cfg["n_heads"], cfg["eps"]; dh = D // nh
    ang = rope_angles(np.arange(T), dh, cfg["rope_base"]); mask = np.triu(np.ones((T, T), bool), 1)
    cache = {"ids": ids, "ang": ang, "layers": []}; X = P["E"][ids]
    for l in range(cfg["n_layers"]):
        c = {"Xin": X}; c["n1"], c["rms1"] = rmsnorm(X, P[f"{l}.g1"], eps)
        Q, K, V = (c["n1"] @ P[f"{l}.W{x}"].T for x in "qkv"); q, k, v = split_heads(Q, nh), split_heads(K, nh), split_heads(V, nh)
        c["qr"], c["kr"], c["vh"] = rope(q, ang), rope(k, ang), v
        c["A"] = softmax(np.where(mask, -np.inf, c["qr"] @ c["kr"].transpose(0, 1, 3, 2) / np.sqrt(dh)))
        c["O"] = join_heads(c["A"] @ v); X = X + c["O"] @ P[f"{l}.Wo"].T; c["Xmid"] = X
        c["n2"], c["rms2"] = rmsnorm(X, P[f"{l}.g2"], eps); c["hid"] = ffn_f(c, P, l); X = X + c["hid"] @ P[f"{l}.Wd"].T
        cache["layers"].append(c)
    cache["XL"] = X; cache["nf"], cache["rmsf"] = rmsnorm(X, P["gf"], eps); return cache["nf"] @ P["Wout"].T, cache

def backward(P, cache, dlogits, cfg=M.CFG):
    D, nh = cfg["D"], cfg["n_heads"]; dh = D // nh; G = {k: np.zeros_like(v) for k, v in P.items()}; fl = lambda a: a.reshape(-1, a.shape[-1])
    G["Wout"] = fl(dlogits).T @ fl(cache["nf"]); dX, G["gf"] = rmsnorm_back(dlogits @ P["Wout"], cache["XL"], P["gf"], cache["rmsf"]); ang = cache["ang"]
    for l in reversed(range(cfg["n_layers"])):
        c = cache["layers"][l]; G[f"{l}.Wd"] = fl(dX).T @ fl(c["hid"]); dg, du = ffn_b(c, dX @ P[f"{l}.Wd"])
        G[f"{l}.Wg"] = fl(dg).T @ fl(c["n2"]); G[f"{l}.Wu"] = fl(du).T @ fl(c["n2"])
        dxf, G[f"{l}.g2"] = rmsnorm_back(dg @ P[f"{l}.Wg"] + du @ P[f"{l}.Wu"], c["Xmid"], P[f"{l}.g2"], c["rms2"]); dX = dX + dxf
        G[f"{l}.Wo"] = fl(dX).T @ fl(c["O"]); dOh = split_heads(dX @ P[f"{l}.Wo"], nh)
        dA = dOh @ c["vh"].transpose(0, 1, 3, 2); dv = c["A"].transpose(0, 1, 3, 2) @ dOh
        draw = c["A"] * (dA - np.sum(dA * c["A"], -1, keepdims=True)) / np.sqrt(dh)
        dQ = join_heads(rope(draw @ c["kr"], -ang)); dK = join_heads(rope(draw.transpose(0, 1, 3, 2) @ c["qr"], -ang)); dV = join_heads(dv)
        for x, d in (("q", dQ), ("k", dK), ("v", dV)): G[f"{l}.W{x}"] = fl(d).T @ fl(c["n1"])
        dxa, G[f"{l}.g1"] = rmsnorm_back(dQ @ P[f"{l}.Wq"] + dK @ P[f"{l}.Wk"] + dV @ P[f"{l}.Wv"], c["Xin"], P[f"{l}.g1"], c["rms1"]); dX = dX + dxa
    np.add.at(G["E"], cache["ids"].ravel(), fl(dX)); return G

EV = FS.encode(FS.ev)
def acc(P, batch=EV):
    inp, tgt, mask = batch; lo, _ = forward(P, inp); ok = ((lo.argmax(-1) == tgt) | (mask == 0)).all(-1); return float(ok.mean())

def run(kind, seed, steps=6000, lr=3e-3, every=100, pairs=None):
    global KIND; KIND = kind; V = lab.load("1_pretrained")["E"].shape[0]; P = M.init_params(V, seed=seed)
    o = M.AdamW(P, lr); rng = np.random.default_rng(seed); pairs = pairs or FS.train_pairs; hit = None; curve = []
    for s in range(steps):
        b = FS.encode([pairs[i] for i in rng.integers(0, len(pairs), 64)])
        lo, c = forward(P, b[0]); L, dl, _ = M.ce_loss(lo, b[1], b[2]); o.step(P, backward(P, c, dl), M.lr_schedule(s, steps, 100))
        if (s + 1) % every == 0:
            a = acc(P); curve.append((s + 1, round(float(L), 4), a))
            if hit is None and a >= 0.9: hit = s + 1; break
    return kind, seed, hit, curve

if __name__ == "__main__":
    arms = sys.argv[1].split("|"); seeds = [int(x) for x in sys.argv[2].split(",")]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    with Pool(2) as p: res = p.starmap(run, [(a, s, steps) for a in arms for s in seeds])
    for r in res: print(r[0], r[1], "hit", r[2], "last", r[3][-1], flush=True)
    json.dump(res, open(f"exp_cglu_{'_'.join(arms)}.json", "w"))
