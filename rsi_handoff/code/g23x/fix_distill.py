"""G23x-fix (add-on): typo IN -> fixed sentence OUT, and whether a student can learn to correct from a parent's
answers on nonsense.

Format (bytes, ctx 128):   <broken sentence> \\x01 <fixed sentence> \\x02
Parent corrector: the suite's G23 parent (a byte GPT pretrained on English, read-only) fine-tuned on (broken -> clean)
pairs with a mix of realistic errors (typos, misspellings, grammar, swapped/dropped/doubled letters, case, spacing,
word order) plus 10% already-correct sentences (so it learns to leave good text alone).

Students start from scratch and learn ONLY the answer part (after \\x01), from:
  labels       the true (broken -> clean) pairs, ordinary training (no parent)        <- baseline
  kd_pairs     the parent's answer distribution on the true pairs (ordinary distillation)
  kd_typo      the parent on pairs with TYPOS ONLY (tests transfer to grammar etc.)
  kd_clean     the parent's own answers when given CORRECT sentences (never sees an error)
  kd_junk      the parent's own answers when given NONSENSE (word salad, random letters): the absurdity test
Measured on held-out sentences, per error type: greedy correction, character error rate (CER) against the clean
sentence vs. just copying the input, the share of errors fixed, exact matches, and how often good text is damaged.
"""
import argparse, json, math, os, sys, time, traceback
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import typo_distill as TD
from typo_distill import GPT, FLAG, Paused, check_pause, REPO

OUT = os.path.join(HERE, "results_fix"); C = dict(d=256, layers=4, heads=4, ctx=128, parent_steps=10000, steps=6000, batch=64)
SEP, END = 1, 2
MIX = ["typo15", "misspell", "grammar", "transpose", "drop", "double", "case", "spacing", "wordorder"]
TESTS = {"typo": ("sub", 0.10), "misspell": ("misspell", 0.30), "grammar": ("grammar", 0.35), "messy": ("messy", 0), "spacing": ("spacing", 0.15),
         "wordorder": ("wordorder", 0.2), "clean": (None, 0)}
FN = {"sub": TD.sub, "misspell": TD.misspell, "grammar": TD.grammar, "messy": TD.messy, "spacing": TD.spacing, "wordorder": TD.wordorder}

def chunk(src, rng, L=56):
    k = int(rng.integers(0, len(src) - 400)); t = " ".join(src[k:k + 400].decode("ascii", "ignore").split()); t = t[t.find(" ") + 1:]
    out = ""
    for w in t.split(" "):
        if len(out) + len(w) + 1 > L: break
        out += (" " if out else "") + w
    return out if len(out) > 20 else chunk(src, rng, L)

def corrupt(clean, kind, rng):
    if kind is None: return clean
    if kind in TD.ARMS: fn, p = TD.ARMS[kind]; return fn(clean, p, rng)
    fn, p = FN[kind] if kind in FN else (None, 0); return fn(clean, p if p else 0, rng)

def encode(noisy, clean, ctx):
    a = noisy.encode()[:62]; b = clean.encode()[:62]; s = list(a) + [SEP] + list(b) + [END]
    x = torch.zeros(ctx + 1, dtype=torch.long); x[:len(s)] = torch.tensor(s); m = torch.zeros(ctx + 1, dtype=torch.bool); m[len(a) + 1: len(s)] = True
    return x, m   # m marks the answer bytes (targets)

def pairs(src, n, kinds, seed, ctx, clean_frac=0.0):
    rng = np.random.default_rng(seed); X, M = [], []
    for _ in range(n):
        c = chunk(src, rng); k = None if rng.random() < clean_frac else kinds[rng.integers(len(kinds))]; x, m = encode(corrupt(c, k, rng), c, ctx); X.append(x); M.append(m)
    return torch.stack(X), torch.stack(M)

def nonsense(src, n, seed, ctx, words):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        if i % 2 == 0:   # word salad: real words in random order
            t = ""
            while len(t) < 50: t += (" " if t else "") + words[rng.integers(len(words))]
        else:            # random letters and spaces with English letter frequencies
            t = "".join(rng.choice(list("etaoinshrdlucmfwypvbgkjqxz      "), size=50))
        out.append(t[:56])
    return out

@torch.no_grad()
def generate(m, prompts, ctx, dev, maxlen=64):
    """Greedy answer for each broken sentence; returns the decoded fixed sentences."""
    m.eval(); res = []
    for i in range(0, len(prompts), 256):
        P = prompts[i:i + 256]; X = torch.zeros(len(P), ctx, dtype=torch.long); L = torch.zeros(len(P), dtype=torch.long)
        for j, p in enumerate(P): b = list(p.encode()[:62]) + [SEP]; X[j, :len(b)] = torch.tensor(b); L[j] = len(b)
        X, L = X.to(dev), L.to(dev); done = torch.zeros(len(P), dtype=torch.bool, device=dev); start = L.clone()
        for _ in range(maxlen):
            if bool(done.all()) or int(L.max()) >= ctx: break
            nxt = m(X)[torch.arange(len(P), device=dev), L - 1].argmax(-1)
            nxt = torch.where(done, torch.zeros_like(nxt), nxt); X[torch.arange(len(P), device=dev), L.clamp(max=ctx - 1)] = nxt
            done |= nxt == END; L = torch.where(done, L, (L + 1).clamp(max=ctx - 1))
        for j in range(len(P)):
            seq = X[j, start[j]:].tolist(); seq = seq[:seq.index(END)] if END in seq else seq; res.append(bytes([c for c in seq if 31 < c < 127]).decode())
    m.train(); return res

def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def build_eval(vab, n=300):
    E = {}
    for t, (k, p) in TESTS.items():
        rng = np.random.default_rng(1000 + len(t)); items = []
        while len(items) < n:
            c = chunk(vab, rng); x = c if k is None else (FN[k](c, p, rng) if k in FN else c)
            if k is None or x != c: items.append((x, c))
        E[t] = items
    return E

def evaluate(m, E, dev):
    r = {}
    for t, items in E.items():
        outs = generate(m, [x for x, _ in items], C["ctx"], dev)
        cer = np.mean([lev(o, c) / max(1, len(c)) for o, (_, c) in zip(outs, items)]); copy = np.mean([lev(x, c) / max(1, len(c)) for x, c in items])
        r[t] = {"cer": round(float(cer), 4), "copy_cer": round(float(copy), 4), "fixed_share": round(float(1 - cer / copy), 4) if copy > 0 else None,
                "exact": round(float(np.mean([o == c for o, (_, c) in zip(outs, items)])), 4), "example": [items[0][0], outs[0], items[0][1]]}
    return r

def train(model, opt, steps, get, dev, kd_par=None, lr=1e-3, obs=None):
    for s in range(steps):
        if obs is not None and s % 500 == 0: obs(s)
        for g in opt.param_groups: g["lr"] = lr * min(1, (s + 1) / 200)
        x, mk = get(); x, mk = x.to(dev), mk.to(dev); inp, tgt, msk = x[:, :-1], x[:, 1:], mk[:, 1:]
        lo = model(inp)
        if kd_par is None: loss = F.cross_entropy(lo[msk], tgt[msk])
        else:
            with torch.no_grad(): t = F.log_softmax(kd_par(inp)[msk], -1)
            loss = F.kl_div(F.log_softmax(lo[msk], -1), t, log_target=True, reduction="batchmean")
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (s + 1) % 100 == 0: check_pause()

def get_parent(seed, data, dev):
    pp = os.path.join(OUT, f"fixparent_s{seed}"); os.makedirs(pp, exist_ok=True)
    par = GPT(C["d"], C["layers"], C["heads"], C["ctx"], seed).to(dev)
    if os.path.exists(os.path.join(pp, "model.pt")): par.load_state_dict(torch.load(os.path.join(pp, "model.pt"), map_location=dev)); par.eval(); return par
    src = os.path.join(REPO, "results", f"g23_parent_d256_L4_n8000_s{seed}", "model.pt"); par.load_state_dict(torch.load(src, map_location=dev))
    X, M = pairs(data[2], 32768, MIX, seed + 10, C["ctx"], clean_frac=0.1); g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(par.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=0.1)
    def get(): i = torch.randint(0, len(X), (C["batch"],), generator=g); return X[i], M[i]
    train(par, opt, C["parent_steps"], get, dev, lr=3e-4)
    ev = evaluate(par, build_eval(data[3]), dev); json.dump(ev, open(os.path.join(pp, "final.json"), "w"), indent=1); print("parent", seed, ev, flush=True)
    torch.save(par.state_dict(), os.path.join(pp, "model.pt")); par.eval(); return par

def run(arm, seed, data, E, dev, words):
    od = os.path.join(OUT, f"fix_{arm}_s{seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): return
    par = get_parent(seed, data, dev); t0 = time.time()
    if arm in ("labels", "kd_pairs"): X, M = pairs(data[2], 32768, MIX, seed + 20, C["ctx"], clean_frac=0.1)
    elif arm == "kd_typo": X, M = pairs(data[2], 32768, ["typo15"], seed + 20, C["ctx"])
    else:   # the parent's OWN answers to correct sentences (kd_clean) or to nonsense (kd_junk)
        rng = np.random.default_rng(seed + 30)
        ins = [chunk(data[2], rng) for _ in range(8192)] if arm == "kd_clean" else nonsense(data[2], 8192, seed + 30, C["ctx"], words)
        outs = generate(par, ins, C["ctx"], dev); X, M = zip(*[encode(i, o, C["ctx"]) for i, o in zip(ins, outs)]); X, M = torch.stack(X), torch.stack(M)
        json.dump([[i, o] for i, o in zip(ins[:20], outs[:20])], open(os.path.join(od, "parent_answers_sample.json"), "w"), indent=1)
    st = GPT(C["d"], C["layers"], C["heads"], C["ctx"], seed + 100).to(dev); opt = torch.optim.AdamW(st.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=0.1)
    g = torch.Generator().manual_seed(seed + 1)
    def get(): i = torch.randint(0, len(X), (C["batch"],), generator=g); return X[i], M[i]
    # waves & frequencies: the parent's noise modes on what THIS student is shown; observed on held-out broken->fixed pairs
    mu, V, pm = TD.parent_modes(par, X[:64, :C["ctx"]].to(dev))
    xv = torch.stack([encode(x, c, C["ctx"])[0] for x, c in E["typo"][:32]])[:, :C["ctx"]].to(dev); wv = []
    obs = lambda s: wv.append([s, TD.waves(st, par, xv, mu, V)])
    train(st, opt, C["steps"], get, dev, kd_par=None if arm == "labels" else par, obs=obs); obs(C["steps"])
    torch.save(st.state_dict(), os.path.join(od, "model.pt"))
    json.dump({"parent_modes_on_this_input": pm, "snapshots": wv}, open(os.path.join(od, "waves.json"), "w"), indent=1)
    res = {"arm": arm, "seed": seed, "eval": evaluate(st, E, dev), "sec": round(time.time() - t0, 1), "parent_top4_var": pm["top4_var"],
           "waves_final": {k: wv[-1][1][k] for k in ("mode_corr_1_4", "mode_corr_5_16", "pos_student", "pos_parent", "rhythm_student", "rhythm_parent")}}
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print(arm, seed, {k: (v["cer"], v["fixed_share"]) for k, v in res["eval"].items()}, flush=True)

def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--after", type=int, default=0)
    a = ap.parse_args(); dev = "cuda"
    if a.after:   # wait for the first add-on to finish (one extra GPU job at a time)
        import psutil
        while psutil.pid_exists(a.after): time.sleep(120)
    data = TD.load_data(); txt = data[2][:5_000_000].decode("ascii", "ignore"); words = [w for w in txt.split() if w.isalpha()][:200000]
    if a.smoke:
        OUT = os.path.join(HERE, "smoke_fix"); C.update(parent_steps=150, steps=150)
        rng = np.random.default_rng(0)
        for k in MIX: c = chunk(data[3], rng); print(k, "|", corrupt(c, k, rng), "->", c)
    os.makedirs(OUT, exist_ok=True); E = build_eval(data[3], 60 if a.smoke else 300)
    jobs = [(arm, s) for s in range(3) for arm in ("labels", "kd_pairs", "kd_junk", "kd_clean", "kd_typo")]
    if a.smoke: C.update(parent_steps=100, steps=100); jobs = [("kd_junk", 0)]
    for arm, s in jobs:
        while True:
            while os.path.exists(FLAG): time.sleep(60)
            try: run(arm, s, data, E, dev, words); break
            except Paused: print("paused; GPU freed, waiting", flush=True)
            except Exception: traceback.print_exc(); print("FAILED", arm, s, flush=True); break
            finally: torch.cuda.empty_cache()
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
