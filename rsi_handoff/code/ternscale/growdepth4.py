"""Scale test of the user's growing-depth ternary network (approved 2026-12-21: "Yes please" to running the scale test
before Plan B). Question: does the advantage of growth + infinite-depth scaling + ternary weights hold, and does it GROW,
when there are many subjects (8 instead of 3), a bigger model, and the strongest standard competitors?

Stream (8 stages): prose, code, maths (the existing data) then stories, science, medicine, law, dialogue (data4\\, made by
prep4.py). Byte level, ctx 128, batch 64, CFG["steps"] per stage, AdamW restarted each stage, cosine schedule.
Model: the ternscale Net (pre-norm, ReLU MLP, head dim 64), d = CFG["d"], sections of CFG["sec"] blocks.
Each family uses its own best learning rate from the ternscale LR sweep (geometric interpolation between swept widths).

Arms (seeds 0, 1, 2; joint seed 0 only):
  seq-r20-float      standard network, normal weights, 20% replay          (the strongest standard method we found)
  seq-r20            same, ternary weights
  grow-r20           the user's network: growth + infinite-depth scaling + old sections learning at 1/10 + 20% replay
  grow-r10           same with 10% replay
  grow-r20-float     the user's network with normal weights                (what ternary adds)
  llamapro-r20-float LLaMA-Pro-style expansion: new blocks interleaved, old blocks frozen, normal weights, no depth
                     scaling, same 20% replay
  lora-r20-float     progressive LoRA: full network trained on stage 1, then each stage adds rank-r adapters to every
                     matrix (older adapters and base frozen), rank matched to the weights one new section adds
  joint-float        all 8 subjects mixed from the start (upper bound, not continual)
Measured after every stage: bits per byte on all 8 subjects (the full stage x subject matrix), forgetting, how well each
new subject is learned (plasticity), trainable weight-steps and measured training minutes.
The whole stage is checkpointed at every stage end, so a pause costs at most one stage. Respects C:\\ttl\\PAUSED.
Results in results_grow4\\.
"""
import argparse, glob, json, math, os, sys, time, traceback
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import growdepth2 as G2
GD, TS, BS = G2.GD, G2.TS, G2.BS
OUT = os.path.join(HERE, "results_grow4"); DATA4 = os.path.join(HERE, "data4")
STREAM = ["prose", "code", "maths", "stories", "science", "medicine", "law", "dialogue"]
CFG = dict(d=384, sec=3, steps=1000, warm=100, lora_r=None)
BASE = dict(mode="grow", replay=0.2, isq=True, old_lr=0.1, place="end", tern=True)
ARMS = {
    "seq-r20-float": dict(mode="seq", tern=False, isq=False, old_lr=0.0),
    "seq-r20": dict(mode="seq", isq=False, old_lr=0.0),
    "grow-r20": dict(),
    "grow-r10": dict(replay=0.1),
    "grow-r20-float": dict(tern=False),
    "llamapro-r20-float": dict(tern=False, isq=False, old_lr=0.0, place="inter"),
    "lora-r20-float": dict(mode="lora", tern=False, isq=False, old_lr=0.0),
    "joint-float": dict(mode="joint", tern=False, isq=False, old_lr=0.0),
}
SEEDS = {"joint-float": (0,)}

def load_data(smoke):
    for d in STREAM[3:]:
        p = os.path.join(DATA4, d)
        if os.path.exists(os.path.join(p, "train.bin")):
            BS.tr[d] = np.memmap(os.path.join(p, "train.bin"), dtype=np.uint8, mode="r")
            BS.va[d] = np.memmap(os.path.join(p, "val.bin"), dtype=np.uint8, mode="r")
        elif smoke:            # smoke test only checks the mechanics: stand-in data
            src = STREAM[STREAM.index(d) % 3]; BS.tr[d], BS.va[d] = BS.tr[src], BS.va[src]
        else:
            raise FileNotFoundError(f"{p} missing: run prep4.py first")

def lr_for(tern, d):
    if d in (128, 256, 512): return TS.best_lr(tern, d)
    lo, hi = max(w for w in (128, 256, 512) if w < d), min(w for w in (128, 256, 512) if w > d)
    a, b = TS.best_lr(tern, lo), TS.best_lr(tern, hi); t = math.log(d / lo) / math.log(hi / lo)
    return math.exp((1 - t) * math.log(a) + t * math.log(b))

def batch(domains, n, rng, dev):
    xs = []
    for _ in range(n):
        arr = BS.tr[domains[rng.integers(len(domains))]]; i = rng.integers(0, len(arr) - BS.C["ctx"] - 1)
        xs.append(torch.from_numpy(np.array(arr[i:i + BS.C["ctx"] + 1], dtype=np.int64)))
    x = torch.stack(xs).to(dev); return x[:, :-1], x[:, 1:]

def mixed(st, replay, n, rng, dev):
    k = int(round(n * replay)) if st > 0 and replay > 0 else 0
    x, y = batch([STREAM[st]], n - k, rng, dev)
    if k:
        xo, yo = batch(STREAM[:st], k, rng, dev); x, y = torch.cat([x, xo]), torch.cat([y, yo])
    return x, y

@torch.no_grad()
def evaluate(m, dev):
    m.eval(); out = {}
    for d in STREAM:
        r = np.random.default_rng(1234); tot = 0.0
        for _ in range(BS.C["eval_batches"]):
            x, y = BS.batch(BS.va[d], BS.C["batch"], r, dev)
            tot += F.cross_entropy(G2.fwd(m, x).reshape(-1, 256), y.reshape(-1)).item()
        out[d] = round(tot / BS.C["eval_batches"] / math.log(2), 4)
    m.train(); out["mean"] = round(float(np.mean([out[d] for d in STREAM])), 4); return out

class LoRALin(nn.Module):
    """A (possibly ternary) base matrix plus a stack of low-rank adapters; only the newest adapter trains."""
    def __init__(s, base):
        super().__init__(); s.base = base; s.A = nn.ParameterList(); s.B = nn.ParameterList()
    def add(s, r):
        o, i = s.base.w.shape; dev = s.base.w.device
        s.A.append(nn.Parameter(torch.randn(r, i, device=dev) / math.sqrt(i))); s.B.append(nn.Parameter(torch.zeros(o, r, device=dev)))
    def forward(s, x):
        y = s.base(x)
        for a, b in zip(s.A, s.B): y = y + F.linear(F.linear(x, a), b)
        return y

def lora_wrap(m):
    for b in m.blocks:
        for name in ("qkv", "o", "up", "dn"): setattr(b, name, LoRALin(getattr(b, name)))

def new_block(d, dev, stage, tern):
    b = TS.Block(d, tern).to(dev); b.stage = stage
    with torch.no_grad(): b.o.w.zero_(); b.dn.w.zero_()          # function-preserving opening
    return b

def run(arm, seed, dev):
    A = dict(BASE, **ARMS[arm]); od = os.path.join(OUT, f"{arm}_s{seed}"); fj = os.path.join(od, "final.json"); ck = os.path.join(od, "ckpt.pt")
    if os.path.exists(fj): return json.load(open(fj))
    os.makedirs(od, exist_ok=True)
    d, sec, S, nst = CFG["d"], CFG["sec"], CFG["steps"], len(STREAM); mode = A["mode"]; grow = mode in ("grow",)
    Lmax = sec * nst; lr = lr_for(A["tern"], d); r_lora = CFG["lora_r"] or max(1, round(12 * d / (16 * nst)))   # a section adds sec*12d^2 weights; one rank costs 16d per block x sec*nst blocks
    if os.path.exists(ck):                                     # resume at the start of the next stage
        C = torch.load(ck, weights_only=False, map_location=dev); m = C["m"].to(dev); hist, compute, st0, spent = C["hist"], C["compute"], C["st"], C["spent"]
        rng = np.random.default_rng(); rng.bit_generator.state = C["rng"]; torch.set_rng_state(C["trng"])
        print({"arm": arm, "seed": seed, "resumed_at_stage": STREAM[st0]}, flush=True)
    else:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = TS.Net(d, sec if grow else Lmax, A["tern"], 1 / math.sqrt(2 * Lmax) if A["isq"] else 1.0).to(dev)
        for b in m.blocks: b.stage = 0
        if mode == "lora": lora_wrap(m)
        hist, compute, st0, spent = [], 0, 0, 0.0
    shared = [m.tok.weight, m.pos, *m.nf.parameters(), *m.head.parameters()]
    stages = [None] if mode == "joint" else range(st0, nst)
    for st in stages:
        t0 = time.time(); Sst = S * nst if mode == "joint" else S
        if grow and st > 0:
            new = [new_block(d, dev, st, A["tern"]) for _ in range(sec)]
            if A["place"] == "end":
                for b in new: m.blocks.append(b)
            else:
                n = len(m.blocks)
                for j, b in enumerate(new): m.blocks.insert(round((j + 1) * n / sec) + j, b)
        if mode == "lora" and st > 0:
            for b in m.blocks:
                for p in b.parameters(): p.requires_grad_(False)
                for name in ("qkv", "o", "up", "dn"): getattr(b, name).add(r_lora)
        groups, old = [], []
        if mode == "lora" and st > 0:
            newp = [l.A[-1] for b in m.blocks for l in (b.qkv, b.o, b.up, b.dn)] + [l.B[-1] for b in m.blocks for l in (b.qkv, b.o, b.up, b.dn)]
            trainable = sum(p.numel() for p in newp)
        else:
            for b in m.blocks:
                if grow and b.stage < st:
                    ps = list(b.parameters())
                    if A["old_lr"] > 0: old += ps
                    else:
                        for p in ps: p.requires_grad_(False)
            newp = [p for b in m.blocks if not (grow and b.stage < st) for p in b.parameters()]
            trainable = sum(t.w.numel() for b in m.blocks if not (grow and b.stage < st and A["old_lr"] == 0) for t in TS.mats(b))
        groups.append(dict(params=newp + shared, mult=1.0))
        if old: groups.append(dict(params=old, mult=A["old_lr"]))
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), weight_decay=BS.C["wd"])
        params = [p for g in groups for p in g["params"]]
        for s in range(Sst):
            sched = min(1, (s + 1) / CFG["warm"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / Sst)))
            for g in opt.param_groups: g["lr"] = lr * g["mult"] * sched
            x, y = batch(STREAM, BS.C["batch"], rng, dev) if mode == "joint" else mixed(st, A["replay"], BS.C["batch"], rng, dev)
            loss = F.cross_entropy(G2.fwd(m, x).reshape(-1, 256), y.reshape(-1))
            if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at stage {st} step {s}")
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            if (s + 1) % 50 == 0: BS.check()
            if s + 1 == 20 and dev == "cuda" and not hist: print({"arm": arm, "seed": seed, "est_min_stage": round((time.time() - t0) / 20 * Sst / 60, 1)}, flush=True)
        compute += trainable * Sst
        ev = evaluate(m, dev); spent += time.time() - t0
        hist.append(dict(stage=st if st is not None else nst - 1, domain=STREAM[st] if st is not None else "all", blocks=len(m.blocks),
                         trainable=trainable, val=ev, sec=round(spent, 1)))
        print({"arm": arm, "seed": seed, "stage": hist[-1]["domain"], "blocks": len(m.blocks), "mean": ev["mean"]}, flush=True)
        if st is not None and st < nst - 1:
            torch.save(dict(m=m, hist=hist, compute=compute, st=st + 1, spent=spent, rng=rng.bit_generator.state, trng=torch.get_rng_state()), ck)
    res = finish(arm, seed, hist, compute, spent, mode); res["cfg"] = dict(A, **{**CFG, "lr": lr, "lora_r": r_lora if mode == "lora" else None})
    json.dump(res, open(fj, "w"), indent=1)
    if os.path.exists(ck): os.remove(ck)
    return res

def finish(arm, seed, hist, compute, spent, mode):
    fin = hist[-1]["val"]
    if mode == "joint":
        return dict(arm=arm, seed=seed, final=fin, forgetting={}, mean_forgetting=0.0, plasticity=None, curve=[],
                    block_weight_steps=compute, history=hist, train_sec=round(spent, 1))
    best = {d: min(h["val"][d] for h in hist[i:]) for i, d in enumerate(STREAM)}
    forget = {d: round(fin[d] - best[d], 4) for d in STREAM}
    # forgetting curve: after stage k, the mean rise of every earlier subject above its best so far
    curve = [round(float(np.mean([hist[k]["val"][d] - min(h["val"][d] for h in hist[i:k + 1]) for i, d in enumerate(STREAM[:k])])), 4) for k in range(1, len(STREAM))]
    plast = round(float(np.mean([hist[i]["val"][STREAM[i]] for i in range(len(STREAM))])), 4)
    return dict(arm=arm, seed=seed, final=fin, forgetting=forget, mean_forgetting=round(float(np.mean([forget[d] for d in STREAM[:-1]])), 4),
                plasticity=plast, curve=curve, block_weight_steps=compute, history=hist, train_sec=round(spent, 1))

def summary():
    rows = {}
    for f in glob.glob(os.path.join(OUT, "*", "final.json")):
        r = json.load(open(f)); rows.setdefault(r["arm"], []).append(r)
    f2 = lambda xs: "/".join(f"{x:.3f}" for x in xs)
    lines = [f"growing-depth scale test: {len(STREAM)} subjects, d {CFG['d']}, sections of {CFG['sec']}, {CFG['steps']} steps per subject "
             "(bits per byte, lower is better; mean over seeds)",
             f"{'arm':<20} {'mean':>7} {'newest':>7} {'forget':>7} {'per seed':<20} {'plastic':>7} {'compute':>8} {'min':>6}"]
    for tag in sorted(rows, key=lambda t: np.mean([r["final"]["mean"] for r in rows[t]])):
        rs = sorted(rows[tag], key=lambda r: r["seed"]); f = lambda k: float(np.mean([k(r) for r in rs]))
        pl = f(lambda r: r["plasticity"]) if rs[0]["plasticity"] is not None else float("nan")
        lines.append(f"{tag:<20} {f(lambda r: r['final']['mean']):7.4f} {f(lambda r: r['final'][STREAM[-1]]):7.4f} {f(lambda r: r['mean_forgetting']):7.4f} "
                     f"{f2([r['mean_forgetting'] for r in rs]):<20} {pl:7.4f} {f(lambda r: r['block_weight_steps']) / 1e9:7.1f}G {f(lambda r: r['train_sec']) / 60:6.1f}")
    lines.append("\nforgetting after each stage (mean rise of all earlier subjects; does the gap widen with more stages?)")
    for tag in sorted(rows):
        cs = [r["curve"] for r in rows[tag] if r["curve"]]
        if cs: lines.append(f"{tag:<20} " + " ".join(f"{v:6.3f}" for v in np.mean(cs, axis=0)))
    lines.append("plastic = mean bpb on each subject right after its own stage; min = measured training minutes")
    txt = "\n".join(lines); print(txt, flush=True); open(os.path.join(OUT, "summary.txt"), "w").write(txt)

def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--summary", action="store_true"); ap.add_argument("--only", default=""); ap.add_argument("--size", action="store_true")
    a = ap.parse_args(); dev = "cpu" if a.cpu else "cuda"
    if a.summary: summary(); return
    load_data(a.smoke); seeds = (0, 1, 2)
    if a.smoke:
        OUT = os.path.join(HERE, "smoke_grow4"); CFG.update(d=128, sec=1, steps=10); BS.C.update(eval_batches=1, batch=8); seeds = (0,)
    if a.size:                       # GPU sizing: peak memory and speed of the largest arm, 30 steps, nothing saved
        OUT = os.path.join(HERE, "size_grow4"); CFG.update(steps=30); BS.C.update(eval_batches=1); seeds = (0,)
    os.makedirs(OUT, exist_ok=True); arms = [x for x in a.only.split(",") if x] or list(ARMS)
    for s in seeds:
        for arm in arms:
            if not (a.smoke or a.size) and s not in SEEDS.get(arm, (0, 1, 2)): continue
            while True:
                while os.path.exists(BS.FLAG): time.sleep(60)
                try:
                    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
                    t = time.time(); run(arm, s, dev); break
                except BS.TD.Paused: print("paused; GPU freed, waiting (resumes from the last finished stage)", flush=True)
                except Exception: traceback.print_exc(); print("FAILED", arm, s, flush=True); break
                finally:
                    if dev == "cuda":
                        if a.size: print({"arm": arm, "peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "sec": round(time.time() - t, 1)}, flush=True)
                        torch.cuda.empty_cache()
    if not (a.smoke or a.size): summary()
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
