"""Condense test (user idea, approved 2026-12-23: "Yes add it"): can a whole section of the trained growing network be
replaced by something far smaller, down to a single neuron, that behaves the same inside the larger network?

1. Train the scale-test winner once (grow-r20-float recipe, 8 subjects, d 384, seed 0) and keep the model
   (growdepth6 arm "F0-save"; reproduces growdepth4's grow-r20-float).
2. For each grown section (subjects 2..8, 3 blocks, about 5.3M weights each) train a replacement
   h -> h + W2 gelu(W1 norm(h)) with k hidden neurons, k in K (k=1 is literally one neuron, 769+384 weights), by matching
   the full network's output (KL to the original model's predictions on a mix of all 8 subjects); everything else frozen.
   Floor: delete the section (k=0). Then the same with every grown section condensed at once.
   Plus dendritic super-neurons (user idea, same day): n neurons with B branches each (SuperNeuron), against plain neurons
   with about the same number of weights.
3. Report bits per byte on every subject before/after, the rise on the section's own subject, and the size ratio.
Results in results_condense\\. One GPU job; respects C:\\ttl\\PAUSED (resumes from finished items).
"""
import argparse, json, math, os, sys, time, traceback
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import growdepth6 as G6
G4, G2, BS, STREAM, CFG = G6.G4, G6.G2, G6.BS, G6.STREAM, G6.CFG
OUT = os.path.join(HERE, "results_condense")
K = (1, 4, 16, 64, 256)
STEPS = 1500
G6.ARMS["F0-save"] = dict(save=True)

class Condensed(nn.Module):
    def __init__(s, d, k):
        super().__init__(); s.k = k
        if k: s.n = nn.LayerNorm(d); s.up = nn.Linear(d, k); s.dn = nn.Linear(k, d); nn.init.zeros_(s.dn.weight); nn.init.zeros_(s.dn.bias)
    def forward(s, h): return h + s.dn(F.gelu(s.up(s.n(h)))) if s.k else h

class SuperNeuron(nn.Module):
    """Dendritic 'super-neuron' (user idea, 2026-12-23): each of n neurons has B dendritic branches that each compute their own
    nonlinearity on their own view of the input; the soma combines the branches with a second nonlinearity and sends one value out
    (like a real neuron: a small two-layer tree inside one cell). Output h + W_out * soma."""
    def __init__(s, d, n, B):
        super().__init__(); s.n_, s.B = n, B; s.k = n
        s.n = nn.LayerNorm(d); s.br = nn.Linear(d, n * B); s.soma = nn.Parameter(torch.randn(n, B) / math.sqrt(B)); s.sb = nn.Parameter(torch.zeros(n))
        s.dn = nn.Linear(n, d); nn.init.zeros_(s.dn.weight); nn.init.zeros_(s.dn.bias)
    def forward(s, h):
        a = F.gelu(s.br(s.n(h))).unflatten(-1, (s.n_, s.B))          # branch activations
        return h + s.dn(F.gelu((a * s.soma).sum(-1) + s.sb))          # soma nonlinearity, one value per neuron

def make(d, spec):
    return SuperNeuron(d, spec[1], spec[2]) if isinstance(spec, tuple) else Condensed(d, spec)

SUPER = ((1, 4), (1, 16), (4, 4), (16, 4))      # (neurons, branches); compare with plain k at similar weight counts

def fwd_sub(m, x, subs):
    """subs: {stage: Condensed}; the blocks of those stages are replaced by the condensed module."""
    h = m.tok(x) + m.pos[: x.shape[1]]; seen = set()
    for b in m.blocks:
        if b.stage in subs:
            if b.stage not in seen: h = subs[b.stage](h); seen.add(b.stage)
            continue
        for f, n in ((b.attn, b.n1), (b.mlp, b.n2)): h = h + m.alpha * f(n(h))
    return m.head(m.nf(h))

@torch.no_grad()
def evaluate(m, subs, dev):
    out = {}
    for d in STREAM:
        r = np.random.default_rng(1234); tot = 0.0
        for _ in range(BS.C["eval_batches"]):
            x, y = BS.batch(BS.va[d], BS.C["batch"], r, dev)
            tot += F.cross_entropy(fwd_sub(m, x, subs).reshape(-1, 256), y.reshape(-1)).item()
        out[d] = round(tot / BS.C["eval_batches"] / math.log(2), 4)
    out["mean"] = round(float(np.mean([out[d] for d in STREAM])), 4); return out

def fit(m, subs, dev, seed):
    params = [p for s in subs.values() for p in s.parameters()]
    if not params: return
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.0); rng = np.random.default_rng(seed)
    for t in range(STEPS):
        for g in opt.param_groups: g["lr"] = 2e-3 * min(1, (t + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t / STEPS)))
        x, _ = G4.batch(STREAM, BS.C["batch"], rng, dev)
        with torch.no_grad(): target = F.log_softmax(G2.fwd(m, x), -1)
        loss = F.kl_div(F.log_softmax(fwd_sub(m, x, subs), -1), target, log_target=True, reduction="batchmean") / x.shape[1]
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if (t + 1) % 50 == 0: BS.check()

def main():
    global OUT, STEPS, K
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(); dev = "cpu" if a.cpu else "cuda"; G4.load_data(a.smoke)
    if a.smoke:
        OUT = os.path.join(HERE, "smoke_condense"); G6.OUT = os.path.join(HERE, "smoke_grow6"); STEPS = 10; K = (1, 16)
        CFG.update(d=128, sec=1, steps=10); BS.C.update(eval_batches=1, batch=8)
    os.makedirs(OUT, exist_ok=True)
    while True:
        while os.path.exists(BS.FLAG): time.sleep(60)
        try: G6.run("F0-save", 0, dev); break
        except BS.TD.Paused: print("paused; waiting", flush=True)
    m = torch.load(os.path.join(G6.OUT, "F0-save_s0", "model.pt"), weights_only=False, map_location=dev).eval()
    for p in m.parameters(): p.requires_grad_(False)
    d = CFG["d"]; stages = sorted({b.stage for b in m.blocks if b.stage > 0})
    sec_w = {s: sum(p.numel() for b in m.blocks if b.stage == s for p in b.parameters()) for s in stages}
    rf = os.path.join(OUT, "results.json"); R = json.load(open(rf)) if os.path.exists(rf) else {}
    if "original" not in R: R["original"] = evaluate(m, {}, dev); json.dump(R, open(rf, "w"), indent=1)
    jobs = [(f"s{s}_k{k}", [s], k) for s in stages for k in (0,) + tuple(K)] + [(f"all_k{k}", stages, k) for k in (0,) + tuple(K)]
    jobs += [(f"s{s}_sup{n}x{B}", [s], ("sup", n, B)) for s in stages for n, B in SUPER] + [(f"all_sup{n}x{B}", stages, ("sup", n, B)) for n, B in SUPER]
    for name, ss, k in jobs:
        if name in R: continue
        while True:
            while os.path.exists(BS.FLAG): time.sleep(60)
            try:
                torch.manual_seed(0); subs = {s: make(d, k).to(dev) for s in ss}; t0 = time.time()
                fit(m, subs, dev, 0); ev = evaluate(m, subs, dev)
                R[name] = dict(stages=ss, k=k, val=ev, weights=sum(p.numel() for s in subs.values() for p in s.parameters()),
                               replaced=sum(sec_w[s] for s in ss), sec=round(time.time() - t0, 1))
                json.dump(R, open(rf, "w"), indent=1); print({"job": name, "mean": ev["mean"]}, flush=True); break
            except BS.TD.Paused: print("paused; GPU freed, waiting", flush=True)
            except Exception: traceback.print_exc(); print("FAILED", name, flush=True); break
            finally:
                if dev == "cuda": torch.cuda.empty_cache()
    o = R["original"]; lines = [f"condense test: replace a grown section of the trained growing network by k plain neurons, or n dendritic super-neurons with B branches (supNxB) (bits per byte, lower is better)",
                                f"original model: mean {o['mean']:.4f}", f"{'job':<10}{'kept weights':>14}{'size ratio':>12}{'mean':>9}{'rise':>8}{'own subj rise':>15}"]
    for name, ss, k in jobs:
        r = R.get(name)
        if not r: continue
        own = np.mean([r["val"][STREAM[s]] - o[STREAM[s]] for s in ss])
        ratio = f"{r['replaced'] / r['weights']:.0f}x" if r["weights"] else "deleted"
        lines.append(f"{name:<10}{r['weights']:>14}{ratio:>12}{r['val']['mean']:>9.4f}{r['val']['mean'] - o['mean']:>8.4f}{own:>15.4f}")
    txt = "\n".join(lines); print(txt, flush=True); open(os.path.join(OUT, "summary.txt"), "w").write(txt); print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
