"""Adaptive data mixing on real text with natural domains (character-level transformer, trained from scratch).
Domains:  prose (Python documentation)  |  code (Python standard library)  |  maths (generated "37*12=444; 81-9=72")
          noise (uniformly random characters: unlearnable)  |  repeat (one paragraph repeated forever: learnable, then useless)
Target: mean held-out loss on prose, code and maths. Mixing rules see held-out losses of ALL five domains.
Arms: uniform, loss (T=1), hybrid, gated.  Model: D=64, 4 layers, 4 heads, H=128, context 64; batch 32; AdamW 3e-3; 1500 steps.
Metric: steps to reach target losses, and loss at the end (checked every 50 steps). 3 seeds.
"""
import json, os, sys, glob, sysconfig, numpy as np
import model as M
from multiprocessing import Pool
import pydoc_data.topics as T

CFG = dict(D=64, n_layers=4, n_heads=4, H=128, rope_base=10000.0, eps=1e-6, max_len=65)
CH = [chr(i) for i in range(32, 127)] + ["\n"]; IDX = {c: i for i, c in enumerate(CH)}; V = len(CH)
def clean(s): return "".join(c if c in IDX else " " for c in s)
prose = clean("\n".join(T.topics.values()))
code = clean("".join(open(f, errors="ignore").read() for f in sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/*.py"))[:60]))
r = np.random.default_rng(0)
def mexpr():
    a, b = r.integers(1, 100, 2); op = r.choice(["+", "-", "*"]); v = a + b if op == "+" else a - b if op == "-" else a * b; return f"{a}{op}{b}={v}"
maths = "; ".join(mexpr() for _ in range(60000))
para = prose[5000:5300]; repeat = (para + "\n") * 400
DOM = {"prose": prose, "code": code, "maths": maths, "repeat": repeat}
REAL = ["prose", "code", "maths"]; FL = ["prose", "code", "maths", "noise", "repeat"]
SPLIT = {d: int(len(t) * 0.9) for d, t in DOM.items()}
def sample(d, rng, n, held=False):
    if d == "noise": return rng.integers(0, V, (n, 65))
    t = DOM[d]; lo, hi = (SPLIT[d], len(t) - 66) if held and d != "repeat" else (0, SPLIT[d] - 66 if d != "repeat" else len(t) - 66)
    st = rng.integers(lo, hi, n); return np.array([[IDX[c] for c in t[s:s + 65]] for s in st])
HELD = {d: sample(d, np.random.default_rng(99), 32, held=True) for d in FL}
def loss_grad(P, X, want_grad=True):
    inp, tgt = X[:, :-1], X[:, 1:]; logits, c = M.forward(P, inp, CFG); L, dl, _ = M.ce_loss(logits, tgt, np.ones(tgt.shape))
    if not want_grad: return L, None
    G, _ = M.backward(P, c, dl, CFG); return L, G

def run(arm, seed, steps=1500, lr=3e-3, K=25, floor=0.03, every=50):
    rng = np.random.default_rng(seed); P = M.init_params(V, CFG, seed=seed); o = M.AdamW(P, lr)
    nf = len(FL); w = np.ones(nf) / nf; prev = None; hist = []; curve = []; mixes = []
    for s in range(steps):
        if arm != "uniform" and s % K == 0:
            L = np.array([loss_grad(P, HELD[d], False)[0] for d in FL]); hist.append(L)
            if arm == "loss": sc = L.copy()
            elif arm == "hybrid": sc = L * (1 + (np.maximum(prev - L, 0) / np.maximum(prev, 1e-9) if prev is not None else 0))
            elif arm == "gated": sc = np.where((hist[-5] - L) / np.maximum(hist[-5], 1e-9) > 0.02, L, 0.0) if len(hist) > 4 else L.copy()
            prev = L
            if sc.sum() <= 0: sc = np.ones(nf)
            w = (1 - nf * floor) * sc / sc.sum() + floor
        counts = rng.multinomial(32, w); X = np.vstack([sample(FL[i], rng, k) for i, k in enumerate(counts) if k])
        _, G = loss_grad(P, X); o.step(P, G, M.lr_schedule(s, steps, 100))
        if (s + 1) % every == 0:
            Ls = {d: round(loss_grad(P, HELD[d], False)[0], 4) for d in FL}
            curve.append((s + 1, Ls, round(float(np.mean([Ls[d] for d in REAL])), 4))); mixes.append(np.round(w, 3).tolist())
    return {"curve": curve, "mixes": mixes}

def job(a):
    arm, seed = a; fn = f"text_runs/{arm}_{seed}.json"
    if os.path.exists(fn): return a, json.load(open(fn))
    r = run(arm, seed); json.dump(r, open(fn, "w")); return a, r

if __name__ == "__main__":
    if sys.argv[1] == "time":
        import time; P = M.init_params(V, CFG); X = sample("prose", np.random.default_rng(0), 32); t = time.time()
        for _ in range(5): loss_grad(P, X)
        print("sec/step", (time.time() - t) / 5, "V", V, {d: len(t_) for d, t_ in DOM.items()}); sys.exit()
    arms = sys.argv[1].split("|"); seeds = [int(x) for x in sys.argv[2].split(",")]
    os.makedirs("text_runs", exist_ok=True)
    with Pool(2) as p: res = p.map(job, [(a, s) for a in arms for s in seeds])
    for (a, s), r in res: print(a, s, "final real-domain loss", r["curve"][-1][2], "final mix", r["mixes"][-1], flush=True)
