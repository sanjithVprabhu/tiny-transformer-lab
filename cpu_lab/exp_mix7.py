"""Deeper data-mixing study on the bigger model (168k params), 7 genuinely different skills (+ optional unlearnable noise).
Skills (distinct prompt formats, existing vocabulary):
  add      "47+38="      -> worked 2-number addition          add3    "12+34+21=" -> worked 3-number addition
  reverse  "4821="       -> "1284"                            sort    "9 3 7 1="  -> "1 3 7 9"
  digitsum "3+7+1+9="    -> "20"                              affine  "=47"       -> "%02d" % ((3*47+7) % 100)
  swap     "47 82="      -> "82 47"                           noise   "47 so="    -> random 2 digits (unlearnable; only with --noise)
Hypotheses (derived from earlier findings):
  M1 temperature : p_f ∝ L_f^T — is sharper focus better?  (T = 0 uniform, 0.5, 1, 2)
  M2 hybrid      : p_f ∝ L_f * (1 + relative drop) — matched loss-prop before; does it hold with 7 skills?
  M3 noise       : raw loss-prop should waste batches on an unlearnable flavour (its loss never falls); the hybrid,
                   which rewards falling loss, should resist.
  M4 per-example : instead of per-flavour weights, draw 192 candidates and train on the 64 with the highest loss
                   (costs 3 extra forward passes per step; counted).
Metric: steps until every REAL skill >= 90% on 40 unseen problems (checked every 50 steps, cap 2000), 2 seeds.
Also: PCA of the uniform run's path (is a 7-skill path still low-dimensional?).
"""
import json, sys, numpy as np
import bench_big as B
import lab, model as M, data as Dt
from multiprocessing import Pool
from exp_flavour_schedule import tok
from tok import PAD, EOS

def add(r): a, b = r.integers(10, 100, 2); ua, ub = a % 10, b % 10; c = (ua + ub) // 10; return f"{a}+{b}=", f"{ua}+{ub}={ua+ub} carry {c} {a//10}+{b//10}+{c}={a//10+b//10+c} so {a+b}"
def add3(r):
    a, b, d = r.integers(10, 100, 3); u = a % 10 + b % 10 + d % 10; c = u // 10
    return f"{a}+{b}+{d}=", f"{a%10}+{b%10}+{d%10}={u} carry {c} {a//10}+{b//10}+{d//10}+{c}={a//10+b//10+d//10+c} so {a+b+d}"
def reverse(r): a = int(r.integers(1000, 10000)); return f"{a}=", str(a)[::-1]
def sort_(r): x = r.integers(0, 10, 4); return " ".join(map(str, x)) + "=", " ".join(map(str, sorted(x)))
def digitsum(r): x = r.integers(0, 10, 4); return "+".join(map(str, x)) + "=", str(int(x.sum()))
def affine(r): a = int(r.integers(10, 100)); return f"={a}", "%02d" % ((3 * a + 7) % 100)
def swap(r): a, b = r.integers(10, 100, 2); return f"{a} {b}=", f"{b} {a}"
def noise(r): a = int(r.integers(10, 100)); return f"{a} so=", "%02d" % int(r.integers(0, 100))
GEN = {"add": add, "add3": add3, "reverse": reverse, "sort": sort_, "digitsum": digitsum, "affine": affine, "swap": swap, "noise": noise}
REAL = ["add", "add3", "reverse", "sort", "digitsum", "affine", "swap"]
def gen(f, n, seed): r = np.random.default_rng(seed); return [GEN[f](r) for _ in range(n)]
TRAIN = {f: gen(f, 3000, i + 1) for i, f in enumerate(GEN)}
TEST = {f: [x for x in gen(f, 600, 100 + i) if x not in TRAIN[f]][:40] for i, f in enumerate(REAL)}
TEST["affine"] = [(f"={a}", "%02d" % ((3 * a + 7) % 100)) for a in range(10, 100, 2)]   # a lookup over 90 inputs: tested on 45 of them
HELD = {f: gen(f, 24, 200 + i) for i, f in enumerate(GEN)}

def enc(items):
    seqs, pls = [], []
    for p, c in items: pt = tok.encode(p, bos=True); seqs.append(pt + tok.encode(c, eos=True)); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]; m = (tgt != PAD).astype(float)
    for i, pl in enumerate(pls): m[i, :pl - 1] = 0
    return inp, tgt, m
HELD_B = {f: enc(HELD[f]) for f in GEN}
def acc(P, f):
    groups = {}
    for p, c in TEST[f]: groups.setdefault(len(tok.encode(p, bos=True)), []).append((p, c))
    ok = 0
    for L, items in groups.items():
        out = M.generate(P, np.array([tok.encode(p, bos=True) for p, _ in items]), max_new=34, eos=EOS)
        for (p, c), row in zip(items, out): row = list(row); ok += tok.decode(row[: row.index(EOS)] if EOS in row else row) == c
    return ok / len(TEST[f])
def per_example_loss(P, b):
    logits, _ = M.forward(P, b[0]); lp = logits - logits.max(-1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    nll = -np.take_along_axis(lp, b[1][..., None], -1)[..., 0]; return (nll * b[2]).sum(1) / np.maximum(b[2].sum(1), 1)

def run(arm, seed, use_noise=False, steps=2000, lr=2e-3, K=25, floor=0.03, every=50, record=False):
    FL = REAL + (["noise"] if use_noise else []); nf = len(FL)
    P = B.load("snap_big_pretrained.npz"); rng = np.random.default_rng(seed); o = M.AdamW(P, lr)
    w = np.ones(nf) / nf; prev = None; done = {}; log = []; extra_fwd = 0; path = []; th0 = lab.flat(P)
    for s in range(steps):
        if arm not in ("uniform", "per-example") and s % K == 0:
            L = np.array([lab.grad(P, HELD_B[f])[0] for f in FL]); extra_fwd += nf * 24 / 64
            if arm.startswith("loss T="): sc = L ** float(arm.split("=")[1])
            elif arm == "hybrid-gated":
                hist = hist + [L] if 'hist' in dir() else [L]
                rel = np.maximum(prev - L, 0) / np.maximum(prev, 1e-9) if prev is not None else 0
                sc = L * (1 + rel)
                if len(hist) > 4: sc = np.where((hist[-5] - L) / np.maximum(hist[-5], 1e-9) > 0.02, sc, 0.0)
            elif arm == "gated":
                hist = hist + [L] if 'hist' in dir() else [L]
                if len(hist) > 4:
                    drop = (hist[-5] - L) / np.maximum(hist[-5], 1e-9)
                    sc = np.where(drop > 0.02, L, 0.0)
                else: sc = L
            elif arm == "hybrid": sc = L * (1 + (np.maximum(prev - L, 0) / np.maximum(prev, 1e-9) if prev is not None else 0))
            prev = L
            if sc.sum() <= 0: sc = np.ones(nf)
            w = (1 - nf * floor) * sc / max(sc.sum(), 1e-12) + floor
        if arm == "per-example":
            cand = [TRAIN[FL[i]][rng.integers(3000)] for i in rng.choice(nf, 192)]
            l = per_example_loss(P, enc(cand)); extra_fwd += 3; items = [cand[i] for i in np.argsort(l)[-64:]]
        else:
            items = [TRAIN[FL[i]][rng.integers(3000)] for i in rng.choice(nf, 64, p=w)]
        _, G = lab.grad(P, enc(items)); o.step(P, G, M.lr_schedule(s, steps, 50))
        if record and s % 10 == 9: path.append(lab.flat(P) - th0)
        if (s + 1) % every == 0:
            a = {f: acc(P, f) for f in REAL}; log.append((s + 1, a, np.round(w, 2).tolist()))
            for f in REAL:
                if a[f] >= 0.9 and f not in done: done[f] = s + 1
            if all(v >= 0.9 for v in a.values()) and not record:
                return {"hit": s + 1, "done_at": done, "extra_forward_steps": round(extra_fwd, 1), "log": log}
    out = {"hit": None, "done_at": done, "extra_forward_steps": round(extra_fwd, 1), "log": log}
    if record:
        X = np.array(path); S = np.linalg.svd(X, compute_uv=False); v = S ** 2 / (S ** 2).sum()
        out["path PCA explained top 1,2,5,10"] = [round(float(v[:k].sum()), 3) for k in (1, 2, 5, 10)]
    return out

import os
def job(a):
    arm, seed, noise_ = a; fn = f"mix7_runs/{arm.replace(' ', '_')}_{seed}_{int(noise_)}.json"
    if os.path.exists(fn): return a, json.load(open(fn))
    lr = 4e-3 if arm.startswith("lr4 ") else 2e-3; base = arm[4:] if arm.startswith("lr4 ") else arm
    r = run(base, seed, noise_, lr=lr); json.dump(r, open(fn, "w"), default=str); return a, r

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "pca": r = run("uniform", 600, steps=1000, record=True); print(r["path PCA explained top 1,2,5,10"], r["done_at"]); json.dump(r, open("mix7_pca.json", "w"), default=str); sys.exit()
    arms = sys.argv[2].split("|"); noise_ = what == "noise"; SEEDS = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [600, 601]
    with Pool(2) as p: res = p.map(job, [(a, s, noise_) for a in arms for s in SEEDS])
    try: allr = json.load(open(f"mix7_{what}.json"))
    except FileNotFoundError: allr = {}
    for a in arms:
        rs = [r for (x, r) in res if x[0] == a]
        allr[a] = {"hits": [r["hit"] for r in rs], "done_at": [r["done_at"] for r in rs], "extra_forward_steps": [r["extra_forward_steps"] for r in rs],
                   "final_mix": [r["log"][-1][2] for r in rs], "logs": [r["log"] for r in rs]}
        print(a, allr[a]["hits"], allr[a]["done_at"], allr[a]["final_mix"], flush=True)
    json.dump(allr, open(f"mix7_{what}.json", "w"), default=str)
