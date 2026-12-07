"""
Shared bench for the speed experiments. One SFT run = start from the pretrained snapshot, train on worked
reasoning (answer-only loss), evaluate greedy reasoning accuracy on 200 unseen problems every `every` steps,
stop at the first evaluation >= 90% (or at `steps`). Everything optional is a knob of train().
"""
import numpy as np
import model as M, data as Dt
from exp_flavour_schedule import tok, pool_pairs, encode, accuracy, train_pairs, pre_texts
from tok import PAD

NAMES = list(np.load("snap_1_pretrained.npz").keys())
def load(s):
    z = np.load(f"snap_{s}.npz"); return {k: z[k].astype(float).copy() for k in z}
flat = lambda G: np.concatenate([G[k].ravel() for k in NAMES])

def soft_ce(logits, q, mask):
    p = M.softmax(logits); n = max(mask.sum(), 1)
    loss = -np.sum(mask[..., None] * q * np.log(p + 1e-30)) / n
    return float(loss), mask[..., None] * (p - q) / n

def grad(P, batch, teacher=None):
    inp, tgt, mask = batch
    logits, c = M.forward(P, inp)
    if teacher is None:
        L, dl, _ = M.ce_loss(logits, tgt, mask)
    else:
        q = M.softmax(M.forward(teacher, inp)[0]); L, dl = soft_ce(logits, q, mask)
    G, _ = M.backward(P, c, dl)
    return L, G

# ---------------------------------------------------------------- Muon (orthogonalised momentum) for hidden matrices
def newton_schulz(G, it=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (np.linalg.norm(G) + 1e-7); tr = X.shape[0] > X.shape[1]
    if tr: X = X.T
    for _ in range(it):
        A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X

class Muon:
    """Muon on 2-D hidden matrices (Wq Wk Wv Wo Wg Wu Wd); AdamW on E, Wout and gains."""
    def __init__(self, P, lr, adam_lr, mu=0.95, wd=0.01):
        self.lr, self.mu, self.wd = lr, mu, wd
        self.hidden = [k for k in P if P[k].ndim == 2 and k not in ("E", "Wout")]
        self.adam = M.AdamW({k: P[k] for k in P if k not in self.hidden}, adam_lr)
        self.m = {k: np.zeros_like(P[k]) for k in self.hidden}
    def step(self, P, G, s):
        norm = np.sqrt(sum(np.sum(g * g) for g in G.values())); sc = min(1.0, 1.0 / (norm + 1e-12))
        rest = {k: P[k] for k in P if k not in self.hidden}
        self.adam.step(rest, {k: G[k] for k in rest}, s)
        for k in self.hidden:
            g = G[k] * sc
            self.m[k] = self.mu * self.m[k] + g
            u = newton_schulz(g + self.mu * self.m[k])
            P[k] -= self.lr * s * (0.2 * np.sqrt(max(P[k].shape)) * u + self.wd * P[k])
        return float(norm)

# ---------------------------------------------------------------- schedules
def cosine(total, warmup=50):
    return lambda s: M.lr_schedule(s, total, warmup)
def hold(warmup=50):
    return lambda s: (s + 1) / warmup if s < warmup else 1.0
def burst(base, start, end, mult):
    return lambda s: base(s) * (mult if start <= s < end else 1.0)

# ---------------------------------------------------------------- one run
def train(seed, steps=600, lr=2e-3, sched=None, opt="adamw", muon_lr=None, trainable=None, P0=None,
          teacher=None, pool=None, sampler=None, every=25, stop=0.9, hook=None, hook_every=None):
    rng = np.random.default_rng(seed)
    P = P0 if P0 is not None else load("1_pretrained")
    P = {k: v.copy() for k, v in P.items()}
    sched = sched or cosine(steps)
    pool = pool or pool_pairs
    o = Muon(P, muon_lr, lr) if opt == "muon" else M.AdamW(P, lr)
    frozen = {k: P[k].copy() for k in P if trainable is not None and k not in trainable}
    curve, hit = [], None
    for s in range(steps):
        if hook and s % hook_every == 0: hook(s, P)
        pairs = sampler(rng, s, P) if sampler else [pool[i] for i in rng.integers(0, len(pool), 64)]
        L, G = grad(P, encode(pairs), teacher)
        o.step(P, G, sched(s))
        for k, v in frozen.items(): P[k][...] = v
        if (s + 1) % every == 0:
            a = accuracy(P); curve.append((s + 1, a))
            if a >= stop and hit is None:
                hit = s + 1
                if hook is None: break
    return {"hit": hit, "curve": curve, "P": P}

def summarise(results):
    """results: list of hit (int or None). Censored runs count as cap+1 for the median."""
    hits = [h for h in results]
    ok = [h for h in hits if h is not None]
    med = float(np.median([h if h is not None else 10 ** 4 for h in hits]))
    return {"n": len(hits), "reached": len(ok), "median_steps": med if med < 10 ** 4 else None,
            "mean_steps_of_reached": round(float(np.mean(ok)), 1) if ok else None, "hits": hits}
