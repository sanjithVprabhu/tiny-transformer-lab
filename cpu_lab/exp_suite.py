"""A2 A3 B1 C1 D1 D2: every arm = 10 seeds of SFT from the pretrained snapshot; metric = steps to 90% accuracy."""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M, data as Dt
from tok import PAD

L2 = (0, 1)
def keys(*suffixes, layers=L2):
    return {f"{l}.{s}" for l in layers for s in suffixes}

# ---------------------------------------------------------------- C1 teleport along exact symmetries
def apply_scalars(P, z):
    """z: dict of log-scalars. Every transform leaves the network's function exactly unchanged."""
    Q = {k: v.copy() for k, v in P.items()}
    for l in L2:
        c = np.exp(z.get(f"{l}.qk", 0)); Q[f"{l}.Wq"] *= c; Q[f"{l}.Wk"] /= c
        c = np.exp(z.get(f"{l}.vo", 0)); Q[f"{l}.Wv"] *= c; Q[f"{l}.Wo"] /= c
        c = np.exp(z.get(f"{l}.ud", 0)); Q[f"{l}.Wu"] *= c; Q[f"{l}.Wd"] /= c
        a = np.exp(z.get(f"{l}.n1", 0)); Q[f"{l}.g1"] *= a
        for k in ("Wq", "Wk", "Wv"): Q[f"{l}.{k}"] /= a
        a = np.exp(z.get(f"{l}.n2", 0)); Q[f"{l}.g2"] *= a
        for k in ("Wg", "Wu"): Q[f"{l}.{k}"] /= a
    a = np.exp(z.get("nf", 0)); Q["gf"] *= a; Q["Wout"] /= a
    return Q

import functools
@functools.lru_cache(None)
def teleport(kind):
    P = lab.load("1_pretrained")
    if kind == "balance":
        z = {}
        for l in L2:
            for name, (A, B) in {"qk": ("Wq", "Wk"), "vo": ("Wv", "Wo"), "ud": ("Wu", "Wd")}.items():
                z[f"{l}.{name}"] = 0.5 * np.log(np.linalg.norm(P[f"{l}.{B}"]) / np.linalg.norm(P[f"{l}.{A}"]))
        return apply_scalars(P, z), z
    b = lab.encode([lab.pool_pairs[i] for i in range(0, 1000, 8)])
    names = [f"{l}.{n}" for l in L2 for n in ("qk", "vo", "ud", "n1", "n2")] + ["nf"]
    z = {n: 0.0 for n in names}
    score = lambda zz: float(np.linalg.norm(lab.flat(lab.grad(apply_scalars(P, zz), b)[1])))
    best = score(z)
    for _ in range(2):
        for n in names:
            for v in np.linspace(-0.7, 0.7, 8):
                t = dict(z); t[n] = v; s = score(t)
                if s > best: best, z = s, t
    return apply_scalars(P, z), z

# ---------------------------------------------------------------- D1 mixed data
from exp_flavour_schedule import tok, train_pairs, pre_texts
def enc_items(items):
    seqs, pls = [], []
    for p, c in items:
        pt = tok.encode(p, bos=True) if p else tok.encode("", bos=True)
        seqs.append(pt + tok.encode(c, eos=True)); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]; mask = (tgt != PAD).astype(float)
    for i, pl in enumerate(pls): mask[i, :pl - 1] = 0
    return inp, tgt, mask
SRC = {
    "reasoning": lambda r: (lambda a, b: (Dt.prompt(a, b), Dt.reasoning(a, b)))(*lab.pool_pairs[r.integers(1000)]),
    "plain facts": lambda r: ("", pre_texts[50000 + r.integers(5000)]),
    "direct answers": lambda r: (lambda a, b: (Dt.prompt(a, b), str(a + b)))(*lab.pool_pairs[r.integers(1000)]),
    "noise": lambda r: ("", " ".join("".join(map(str, r.integers(0, 10, r.integers(1, 4)))) for _ in range(6))),
}
SN = list(SRC)
held = enc_items([(Dt.prompt(a, b), Dt.reasoning(a, b)) for a, b in train_pairs[1200:1264]])

def mixed_train(seed, method, steps=600):
    rng = np.random.default_rng(seed)
    P = lab.load("1_pretrained"); opt = M.AdamW(P, 2e-3); w = np.ones(4) / 4; hit = None; mixes = []
    for s in range(steps):
        if method == "interaction" and s % 25 == 0:
            gt = lab.flat(lab.grad(P, held)[1]); sc = []
            for n in SN:
                sc.append(lab.flat(lab.grad(P, enc_items([SRC[n](rng) for _ in range(16)]))[1]) @ gt)
            sc = np.maximum(np.array(sc), 0); w = 0.8 * sc / max(sc.sum(), 1e-12) + 0.05; mixes.append(w.round(2).tolist())
        src = rng.choice(4, 64, p=w)
        _, G = lab.grad(P, enc_items([SRC[SN[i]](rng) for i in src]))
        opt.step(P, G, M.lr_schedule(s, steps, 50))
        if (s + 1) % 25 == 0 and lab.accuracy(P) >= 0.9: hit = s + 1; break
    return hit, mixes

# ---------------------------------------------------------------- arms
def arm(name, seed):
    T = lab.train
    if name == "baseline (AdamW 2e-3, cosine 600)": return T(seed)["hit"]
    if name == "A2 hold LR (no decay)": return T(seed, sched=lab.hold())["hit"]
    if name == "A2 3x LR burst, steps 100-150": return T(seed, sched=lab.burst(lab.cosine(600), 100, 150, 3.0))["hit"]
    if name == "A2 peak LR 4e-3": return T(seed, lr=4e-3)["hit"]
    if name == "A2 peak LR 8e-3": return T(seed, lr=8e-3)["hit"]
    if name == "A3 attention only": return T(seed, trainable=keys("Wq", "Wk", "Wv", "Wo", "g1"))["hit"]
    if name == "A3 MLP only": return T(seed, trainable=keys("Wg", "Wu", "Wd", "g2"))["hit"]
    if name == "A3 layer 1 only": return T(seed, trainable=keys("g1", "Wq", "Wk", "Wv", "Wo", "g2", "Wg", "Wu", "Wd", layers=(0,)))["hit"]
    if name == "A3 layer 2 only": return T(seed, trainable=keys("g1", "Wq", "Wk", "Wv", "Wo", "g2", "Wg", "Wu", "Wd", layers=(1,)))["hit"]
    if name == "A3 embeddings + output only": return T(seed, trainable={"E", "Wout", "gf"})["hit"]
    if name == "B1 AdamW 1e-3": return T(seed, lr=1e-3)["hit"]
    if name.startswith("B1 Muon"): return T(seed, opt="muon", muon_lr=float(name.split()[-1]))["hit"]
    if name == "C1 teleport steepest + LR 4e-3": return T(seed, lr=4e-3, P0=teleport("steepest")[0])["hit"]
    if name.startswith("C1 teleport"): return T(seed, P0=teleport(name.split()[-1])[0])["hit"]
    if name == "D1 random mix (25% reasoning)": return mixed_train(seed, "random")[0]
    if name == "D1 interaction mix": return mixed_train(seed, "interaction")[0]
    if name == "D2 one-hot, 100 problems": return T(seed, pool=lab.pool_pairs[:100])["hit"]
    if name == "D2 distill, 100 problems": return T(seed, pool=lab.pool_pairs[:100], teacher=lab.load("3_rl"))["hit"]
    if name == "D2 distill, 1000 problems": return T(seed, teacher=lab.load("3_rl"))["hit"]
    raise KeyError(name)

def job(a): return a[0], a[1], arm(*a)

if __name__ == "__main__":
    names = sys.argv[1].split("|"); seeds = range(200, 200 + int(sys.argv[2]))
    with Pool(2) as p: res = p.map(job, [(n, s) for n in names for s in seeds])
    try: allr = json.load(open("exp_suite.json"))
    except FileNotFoundError: allr = {}
    for n in names:
        allr[n] = lab.summarise([h for (m, s, h) in res if m == n])
        print(n, {k: v for k, v in allr[n].items()}, flush=True)
    json.dump(allr, open("exp_suite.json", "w"), indent=1)
