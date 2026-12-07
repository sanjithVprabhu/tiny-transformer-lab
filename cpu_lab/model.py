"""
A complete small transformer in NumPy with a hand-written backward pass.

Per layer (Llama-style, pre-norm):
    n1   = RMSNorm(X; g1)
    Q,K,V = n1 Wq^T, n1 Wk^T, n1 Wv^T             split into heads
    Qr,Kr = RoPE(Q), RoPE(K)                       rotate slot pairs by position
    S    = Qr Kr^T / sqrt(dh) + causal mask
    A    = softmax(S)                              per row
    O    = A V                                     heads joined back together
    X    = X + O Wo^T                              attention deposit
    n2   = RMSNorm(X; g2)
    hid  = SiLU(n2 Wg^T) * (n2 Wu^T)               SwiGLU
    X    = X + hid Wd^T                            FFN deposit
Then: nf = RMSNorm(X; gf), logits = nf Wout^T.

Conventions: rows are tokens, a weight W of shape (out, in) is applied as X @ W.T,
positions start at 0, arrays are (batch, time, width).
"""

import numpy as np

CFG = dict(D=32, n_layers=2, n_heads=2, H=64, rope_base=10000.0, eps=1e-6, max_len=40)


# ------------------------------------------------------------------ init
def init_params(V, cfg=CFG, seed=0):
    rng = np.random.default_rng(seed)
    D, H, L = cfg["D"], cfg["H"], cfg["n_layers"]
    P = {"E": rng.normal(0, 0.5, (V, D))}
    for l in range(L):
        P[f"{l}.g1"] = np.ones(D)
        P[f"{l}.Wq"] = rng.normal(0, D ** -0.5, (D, D))
        P[f"{l}.Wk"] = rng.normal(0, D ** -0.5, (D, D))
        P[f"{l}.Wv"] = rng.normal(0, D ** -0.5, (D, D))
        P[f"{l}.Wo"] = rng.normal(0, 0.5 * D ** -0.5, (D, D))
        P[f"{l}.g2"] = np.ones(D)
        P[f"{l}.Wg"] = rng.normal(0, D ** -0.5, (H, D))
        P[f"{l}.Wu"] = rng.normal(0, D ** -0.5, (H, D))
        P[f"{l}.Wd"] = rng.normal(0, 0.5 * H ** -0.5, (D, H))
    P["gf"] = np.ones(D)
    P["Wout"] = rng.normal(0, D ** -0.5, (V, D))
    return P


# ------------------------------------------------------------------ pieces
def rmsnorm(x, g, eps):
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms * g, rms


def rmsnorm_back(dy, x, g, rms):
    d = x.shape[-1]
    gdy = g * dy
    dx = gdy / rms - x * np.sum(gdy * x, axis=-1, keepdims=True) / (d * rms ** 3)
    dg = np.sum(dy * x / rms, axis=tuple(range(dy.ndim - 1)))
    return dx, dg


def rope_angles(positions, dh, base):
    speeds = base ** (-2.0 * np.arange(dh // 2) / dh)
    return np.asarray(positions)[:, None] * speeds[None, :]       # (T, dh/2)


def rope(x, ang):
    """x: (..., T, dh); rotates slot pairs (0,1), (2,3), ... by ang (T, dh/2)."""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


def softmax(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def split_heads(x, nh):                      # (B,T,D) -> (B,nh,T,dh)
    B, T, D = x.shape
    return x.reshape(B, T, nh, D // nh).transpose(0, 2, 1, 3)


def join_heads(x):                           # (B,nh,T,dh) -> (B,T,D)
    B, nh, T, dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, nh * dh)


# ------------------------------------------------------------------ forward
def forward(P, ids, cfg=CFG):
    """ids: (B,T) int array. Returns logits (B,T,V) and a cache of every intermediate."""
    ids = np.asarray(ids)
    B, T = ids.shape
    D, nh, eps = cfg["D"], cfg["n_heads"], cfg["eps"]
    dh = D // nh
    ang = rope_angles(np.arange(T), dh, cfg["rope_base"])
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    cache = {"ids": ids, "ang": ang, "layers": []}
    X = P["E"][ids]
    cache["X0"] = X
    for l in range(cfg["n_layers"]):
        c = {"Xin": X}
        c["n1"], c["rms1"] = rmsnorm(X, P[f"{l}.g1"], eps)
        c["Q"] = c["n1"] @ P[f"{l}.Wq"].T
        c["K"] = c["n1"] @ P[f"{l}.Wk"].T
        c["V"] = c["n1"] @ P[f"{l}.Wv"].T
        q, k, v = split_heads(c["Q"], nh), split_heads(c["K"], nh), split_heads(c["V"], nh)
        c["qr"], c["kr"], c["vh"] = rope(q, ang), rope(k, ang), v
        c["S"] = np.where(mask, -np.inf, c["qr"] @ c["kr"].transpose(0, 1, 3, 2) / np.sqrt(dh))
        c["A"] = softmax(c["S"])
        c["O"] = join_heads(c["A"] @ v)
        c["attn"] = c["O"] @ P[f"{l}.Wo"].T
        X = X + c["attn"]
        c["Xmid"] = X
        c["n2"], c["rms2"] = rmsnorm(X, P[f"{l}.g2"], eps)
        c["gate"] = c["n2"] @ P[f"{l}.Wg"].T
        c["sig"] = sigmoid(c["gate"])
        c["silu"] = c["gate"] * c["sig"]
        c["up"] = c["n2"] @ P[f"{l}.Wu"].T
        c["hid"] = c["silu"] * c["up"]
        c["ffn"] = c["hid"] @ P[f"{l}.Wd"].T
        X = X + c["ffn"]
        c["Xout"] = X
        cache["layers"].append(c)
    cache["XL"] = X
    cache["nf"], cache["rmsf"] = rmsnorm(X, P["gf"], eps)
    cache["logits"] = cache["nf"] @ P["Wout"].T
    return cache["logits"], cache


# ------------------------------------------------------------------ backward
def backward(P, cache, dlogits, cfg=CFG):
    """Given dL/dlogits (B,T,V), return gradients for every parameter and every activation."""
    D, nh = cfg["D"], cfg["n_heads"]
    dh = D // nh
    G = {k: np.zeros_like(v) for k, v in P.items()}
    acts = {"dlogits": dlogits, "layers": [None] * cfg["n_layers"]}
    B, T, V = dlogits.shape
    flat = lambda a: a.reshape(-1, a.shape[-1])

    G["Wout"] = flat(dlogits).T @ flat(cache["nf"])
    dnf = dlogits @ P["Wout"]
    dX, G["gf"] = rmsnorm_back(dnf, cache["XL"], P["gf"], cache["rmsf"])
    acts["dnf"], acts["dXL"] = dnf, dX
    ang = cache["ang"]

    for l in reversed(range(cfg["n_layers"])):
        c, a = cache["layers"][l], {"dXout": dX}
        # ---- FFN (residual: X_out = X_mid + ffn)
        dffn = dX
        G[f"{l}.Wd"] = flat(dffn).T @ flat(c["hid"])
        a["dhid"] = dffn @ P[f"{l}.Wd"]
        a["dsilu"] = a["dhid"] * c["up"]
        a["dup"] = a["dhid"] * c["silu"]
        a["dgate"] = a["dsilu"] * c["sig"] * (1 + c["gate"] * (1 - c["sig"]))
        G[f"{l}.Wg"] = flat(a["dgate"]).T @ flat(c["n2"])
        G[f"{l}.Wu"] = flat(a["dup"]).T @ flat(c["n2"])
        a["dn2"] = a["dgate"] @ P[f"{l}.Wg"] + a["dup"] @ P[f"{l}.Wu"]
        dxf, G[f"{l}.g2"] = rmsnorm_back(a["dn2"], c["Xmid"], P[f"{l}.g2"], c["rms2"])
        dX = dX + dxf
        a["dXmid"] = dX
        # ---- attention (residual: X_mid = X_in + attn)
        dattn = dX
        G[f"{l}.Wo"] = flat(dattn).T @ flat(c["O"])
        a["dO"] = dattn @ P[f"{l}.Wo"]
        dOh = split_heads(a["dO"], nh)
        a["dA"] = dOh @ c["vh"].transpose(0, 1, 3, 2)
        dv = c["A"].transpose(0, 1, 3, 2) @ dOh
        a["dS"] = c["A"] * (a["dA"] - np.sum(a["dA"] * c["A"], axis=-1, keepdims=True))
        draw = a["dS"] / np.sqrt(dh)
        dqr = draw @ c["kr"]
        dkr = draw.transpose(0, 1, 3, 2) @ c["qr"]
        a["dQ"] = join_heads(rope(dqr, -ang))          # rotation backward = rotate back
        a["dK"] = join_heads(rope(dkr, -ang))
        a["dV"] = join_heads(dv)
        G[f"{l}.Wq"] = flat(a["dQ"]).T @ flat(c["n1"])
        G[f"{l}.Wk"] = flat(a["dK"]).T @ flat(c["n1"])
        G[f"{l}.Wv"] = flat(a["dV"]).T @ flat(c["n1"])
        a["dn1"] = a["dQ"] @ P[f"{l}.Wq"] + a["dK"] @ P[f"{l}.Wk"] + a["dV"] @ P[f"{l}.Wv"]
        dxa, G[f"{l}.g1"] = rmsnorm_back(a["dn1"], c["Xin"], P[f"{l}.g1"], c["rms1"])
        dX = dX + dxa
        a["dXin"] = dX
        acts["layers"][l] = a
    acts["dX0"] = dX
    np.add.at(G["E"], cache["ids"].ravel(), flat(dX))
    return G, acts


# ------------------------------------------------------------------ losses
def ce_loss(logits, targets, weights):
    """Weighted cross-entropy. weights (B,T): loss mask (SFT) or any per-token weight.
    Returns loss and dL/dlogits."""
    B, T, V = logits.shape
    p = softmax(logits)
    logp = np.log(np.take_along_axis(p, targets[..., None], -1)[..., 0] + 1e-30)
    norm = max(np.sum(np.abs(weights) > 0), 1)
    loss = -np.sum(weights * logp) / norm
    onehot = np.zeros_like(p)
    np.put_along_axis(onehot, targets[..., None], 1.0, -1)
    dlogits = weights[..., None] * (p - onehot) / norm
    return float(loss), dlogits, p


def kl_to_ref(logits, ref_logits, mask):
    """Mean over masked tokens of KL(pi || pi_ref) over the full vocabulary, and its gradient."""
    p, pr = softmax(logits), softmax(ref_logits)
    lp, lpr = np.log(p + 1e-30), np.log(pr + 1e-30)
    kl_tok = np.sum(p * (lp - lpr), -1)                       # (B,T)
    n = max(mask.sum(), 1)
    kl = float(np.sum(kl_tok * mask) / n)
    dlogits = p * ((lp - lpr) - kl_tok[..., None]) * mask[..., None] / n
    return kl, dlogits


# ------------------------------------------------------------------ generation with a KV cache
def step(P, tok, pos, kv, cfg=CFG):
    """One new token per sequence. tok (B,), pos int, kv: list per layer of [K (B,nh,t,dh), V]."""
    D, nh, eps = cfg["D"], cfg["n_heads"], cfg["eps"]
    dh = D // nh
    ang = rope_angles([pos], dh, cfg["rope_base"])
    X = P["E"][tok][:, None, :]                                # (B,1,D)
    for l in range(cfg["n_layers"]):
        n1, _ = rmsnorm(X, P[f"{l}.g1"], eps)
        q = rope(split_heads(n1 @ P[f"{l}.Wq"].T, nh), ang)
        k = rope(split_heads(n1 @ P[f"{l}.Wk"].T, nh), ang)
        v = split_heads(n1 @ P[f"{l}.Wv"].T, nh)
        kv[l][0] = k if kv[l][0] is None else np.concatenate([kv[l][0], k], 2)
        kv[l][1] = v if kv[l][1] is None else np.concatenate([kv[l][1], v], 2)
        S = q @ kv[l][0].transpose(0, 1, 3, 2) / np.sqrt(dh)   # only past and self are cached
        A = softmax(S)
        X = X + join_heads(A @ kv[l][1]) @ P[f"{l}.Wo"].T
        n2, _ = rmsnorm(X, P[f"{l}.g2"], eps)
        g = n2 @ P[f"{l}.Wg"].T
        X = X + ((g * sigmoid(g)) * (n2 @ P[f"{l}.Wu"].T)) @ P[f"{l}.Wd"].T
    nf, _ = rmsnorm(X, P["gf"], eps)
    return (nf @ P["Wout"].T)[:, 0, :]


def sample_next(logits, rng, temperature=1.0, top_p=1.0):
    if temperature == 0:
        return np.argmax(logits, -1)
    p = softmax(logits / temperature)
    if top_p < 1.0:
        order = np.argsort(-p, -1)
        ps = np.take_along_axis(p, order, -1)
        keep = np.cumsum(ps, -1) - ps < top_p                 # smallest set reaching top_p
        ps = np.where(keep, ps, 0.0)
        ps /= ps.sum(-1, keepdims=True)
        u = rng.random((p.shape[0], 1))
        idx = (np.cumsum(ps, -1) < u).sum(-1)
        return np.take_along_axis(order, idx[:, None], -1)[:, 0]
    u = rng.random((p.shape[0], 1))
    return np.minimum((np.cumsum(p, -1) < u).sum(-1), p.shape[1] - 1)


def generate(P, prompts, max_new, eos, rng=None, temperature=0.0, top_p=1.0, cfg=CFG):
    """prompts: (B,Tp) equal-length token arrays. Returns generated tokens (B,max_new)."""
    rng = rng or np.random.default_rng(0)
    prompts = np.asarray(prompts)
    B, Tp = prompts.shape
    kv = [[None, None] for _ in range(cfg["n_layers"])]
    for t in range(Tp):                                        # prefill, token by token
        logits = step(P, prompts[:, t], t, kv, cfg)
    out = np.zeros((B, max_new), dtype=int)
    done = np.zeros(B, dtype=bool)
    for i in range(max_new):
        tok = sample_next(logits, rng, temperature, top_p)
        tok = np.where(done, eos, tok)
        out[:, i] = tok
        done |= tok == eos
        if done.all():
            out = out[:, : i + 1]
            break
        logits = step(P, tok, Tp + i, kv, cfg)
    return out


# ------------------------------------------------------------------ optimizer
class AdamW:
    def __init__(self, P, lr, betas=(0.9, 0.99), eps=1e-8, wd=0.01):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, wd
        self.m = {k: np.zeros_like(v) for k, v in P.items()}
        self.v = {k: np.zeros_like(v) for k, v in P.items()}
        self.t = 0

    def step(self, P, G, lr_scale=1.0, clip=1.0):
        norm = np.sqrt(sum(np.sum(g * g) for g in G.values()))
        scale = min(1.0, clip / (norm + 1e-12))                # gradient clipping
        self.t += 1
        lr = self.lr * lr_scale
        for k in P:
            g = G[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            P[k] -= lr * mh / (np.sqrt(vh) + self.eps)
            if P[k].ndim == 2 and k != "E":                     # decoupled weight decay on matrices
                P[k] -= lr * self.wd * P[k]
        return float(norm)


def lr_schedule(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * prog))       # cosine down to 10% of peak
