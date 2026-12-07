"""Flavour scheduling with genuinely different skills (multi-task SFT from the pretrained model).
Four flavours, each a different procedure, all in the existing vocabulary:
  add      "47+38="    -> "7+8=15 carry 1 4+3+1=8 so 85"        (worked addition, the original task)
  add3     "12+34+21=" -> "2+4+1=7 carry 0 1+3+2+0=6 so 67"     (three numbers: extends add)
  reverse  "47="       -> "74"                                   (copying in reverse: attention skill)
  sort     "9 3 7="    -> "3 7 9"                                (sorting digits: comparison skill)
Goal: every flavour >= 90% exact-match on 50 unseen problems. Metric: steps until ALL four reach 90%.
Arms:  uniform     : each batch 25% of each flavour
       loss-prop   : every 25 steps, sample flavours in proportion to their held-out loss (what is not yet learned)
       interaction : every 25 steps, s_f = g_f . G (G = sum of held-out gradients of all flavours), p ∝ max(s_f,0)+floor
"""
import json, sys, numpy as np
from multiprocessing import Pool
import model as M, lab
from exp_flavour_schedule import tok
from tok import PAD, EOS

def add(a, b):
    ua, ub, ta, tb = a % 10, b % 10, a // 10, b // 10; us = ua + ub; c = us // 10
    return f"{a}+{b}=", f"{ua}+{ub}={us} carry {c} {ta}+{tb}+{c}={ta + tb + c} so {a + b}"
def add3(a, b, d):
    u = a % 10 + b % 10 + d % 10; c = u // 10; t = a // 10 + b // 10 + d // 10 + c
    return f"{a}+{b}+{d}=", f"{a % 10}+{b % 10}+{d % 10}={u} carry {c} {a // 10}+{b // 10}+{d // 10}+{c}={t} so {a + b + d}"
def rev(a): return f"{a}=", str(a)[::-1]
def srt(x): return " ".join(map(str, x)) + "=", " ".join(map(str, sorted(x)))
def make(name, r):
    if name == "add": return add(*r.integers(10, 100, 2))
    if name == "add3": return add3(*r.integers(10, 100, 3))
    if name == "reverse": return rev(int(r.integers(1000, 10000)))
    return srt(r.integers(0, 10, 4))
FL = ["add", "add3", "reverse", "sort"]
def gen(name, n, seed):                           # disjoint train/test by seed range
    r = np.random.default_rng(seed); return [make(name, r) for _ in range(n)]
TRAIN = {f: gen(f, 2000, 1 + i) for i, f in enumerate(FL)}
TEST = {f: [x for x in gen(f, 400, 100 + i) if x not in TRAIN[f]][:50] for i, f in enumerate(FL)}
HELD = {f: gen(f, 32, 200 + i) for i, f in enumerate(FL)}

def enc(items):
    seqs, pls = [], []
    for p, c in items:
        pt = tok.encode(p, bos=True); seqs.append(pt + tok.encode(c, eos=True)); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]; mask = (tgt != PAD).astype(float)
    for i, pl in enumerate(pls): mask[i, :pl - 1] = 0
    return inp, tgt, mask
HELD_B = {f: enc(HELD[f]) for f in FL}

def acc(P, f):
    prompts = np.array([tok.encode(p, bos=True) for p, _ in TEST[f]])
    out = M.generate(P, prompts, max_new=30, eos=EOS, temperature=0.0); ok = 0
    for (p, c), row in zip(TEST[f], out):
        row = list(row); ok += tok.decode(row[: row.index(EOS)] if EOS in row else row) == c
    return ok / len(TEST[f])

def run(method, seed, steps=1500, lr=2e-3, K=25, floor=0.05):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, lr)
    w = np.ones(4) / 4; hit = None; log = []; done_at = {}
    for s in range(steps):
        if method != "uniform" and s % K == 0:
            if method == "loss-prop":
                sc = np.array([lab.grad(P, HELD_B[f])[0] for f in FL])
            else:
                g = np.array([lab.flat(lab.grad(P, HELD_B[f])[1]) for f in FL]); sc = np.maximum(g @ g.sum(0), 0)
            w = (1 - 4 * floor) * sc / max(sc.sum(), 1e-12) + floor
        fs = rng.choice(4, 64, p=w)
        items = [TRAIN[FL[i]][rng.integers(2000)] for i in fs]
        _, G = lab.grad(P, enc(items)); o.step(P, G, M.lr_schedule(s, steps, 50))
        if (s + 1) % 50 == 0:
            a = {f: acc(P, f) for f in FL}; log.append((s + 1, a, [round(x, 2) for x in w]))
            for f in FL:
                if a[f] >= 0.9 and f not in done_at: done_at[f] = s + 1
            if all(v >= 0.9 for v in a.values()): hit = s + 1; break
    return {"hit": hit, "done_at": done_at, "log": log}

def job(a): return a[0], a[1], run(*a)

if __name__ == "__main__":
    seeds = range(400, 400 + int(sys.argv[1])); arms = sys.argv[2].split("|") if len(sys.argv) > 2 else ["uniform", "loss-prop", "interaction"]
    with Pool(2) as p: res = p.map(job, [(m, s) for m in arms for s in seeds])
    try: out = json.load(open("exp_flavours2.json"))
    except FileNotFoundError: out = {}
    for m in arms:
        rs = [r[2] for r in res if r[0] == m]
        out[m] = {"summary": lab.summarise([r["hit"] for r in rs]),
                  "first_90_per_flavour": [r["done_at"] for r in rs], "logs": [r["log"] for r in rs]}
        print(m, out[m]["summary"], out[m]["first_90_per_flavour"], flush=True)
    json.dump(out, open("exp_flavours2.json", "w"))
