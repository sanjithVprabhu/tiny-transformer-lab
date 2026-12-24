"""Scale-test follow-ups (approved 2026-12-22: "Add all the necessary follow-ups"). Same 8-subject stream, model width,
steps, metrics and checkpointing as growdepth4.py; results in results_grow6\\ (summary also lists the growdepth4 arms).

Seed-0 scale result that these follow up: the user's growing network with normal weights (grow-r20-float) beat LLaMA-Pro
on quality and forgetting and forgot 1.8x less than the standard method in 43% less time, but its overall quality and
its learning of new subjects were worse than the standard method's; ternary hurt at this scale; 10% replay was too little.
All arms: the user's recipe (growth, infinite-depth scaling, old sections at 1/10 learning rate), normal weights, 20%
replay unless stated. Seeds 0 and 1.
  F1 sec6        new sections of 6 blocks instead of 3              (capacity for new subjects)
  F2 base6       first section of 6 blocks, then sections of 3      (a stronger start)
  F3 shared-slow shared parts (token table, positions, final norm, head) learn at 1/10 after subject 1 (the leak)
  F4 shared-frz  shared parts frozen after subject 1
  F5 old-0.01    old sections at 1/100 instead of 1/10
  F6 kd          teacher distillation on the replay part (the model as it was after the previous subject)
  F7 r30         30% replay
  F8 hybrid      new sections train with normal weights and are converted to ternary when their subject ends; old
                 sections then keep learning slowly as ternary (cheap old knowledge, flexible new learning)
  F9 sec6-kd-shared-slow   the three most likely fixes together
"""
import argparse, copy, glob, json, math, os, sys, time, traceback
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import growdepth4 as G4
G2, TS, BS, STREAM, CFG = G4.G2, G4.TS, G4.BS, G4.STREAM, G4.CFG
OUT = os.path.join(HERE, "results_grow6")
BASE = dict(replay=0.2, old_lr=0.1, tern=False, sec_new=None, sec0=None, shared_lr=1.0, kd=0.0, hybrid=False, dend=False)

class DendGate(torch.nn.Module):
    """Active dendrites (Numenta, Iyer et al. 2022; user-approved 2026-12-23 "add the active dendrites test"): each output unit of
    a sub-layer has S dendritic segments that read a context vector (the causal running mean of the layer input, so no task label
    is needed); the strongest segment gates the unit: gate = 2 sigmoid(max_s seg_s . ctx). Starts at gate 1 (function-preserving)."""
    def __init__(s, d, S=4, r=32):
        super().__init__(); s.ctx = torch.nn.Linear(d, r); s.seg = torch.nn.Parameter(torch.zeros(S, r, d))
    def forward(s, u):
        T = u.shape[1]; c = u.cumsum(1) / torch.arange(1, T + 1, device=u.device, dtype=u.dtype).view(1, T, 1)
        return 2 * torch.sigmoid(torch.einsum("btr,srd->btsd", s.ctx(c), s.seg).amax(2))
ARMS = {
    "F1-sec6": dict(sec_new=6), "F2-base6": dict(sec0=6), "F3-shared-slow": dict(shared_lr=0.1), "F4-shared-frz": dict(shared_lr=0.0),
    "F5-old-0.01": dict(old_lr=0.01), "F6-kd": dict(kd=1.0), "F7-r30": dict(replay=0.3), "F8-hybrid": dict(hybrid=True),
    "F9-sec6-kd-shared-slow": dict(sec_new=6, kd=1.0, shared_lr=0.1),
    "F10-active-dendrites": dict(dend=True),
}
SEEDS = (0, 1)

def set_tern(b, on):
    for t in TS.mats(b): t.ternary = on

def run(arm, seed, dev):
    A = dict(BASE, **ARMS[arm]); od = os.path.join(OUT, f"{arm}_s{seed}"); fj = os.path.join(od, "final.json"); ck = os.path.join(od, "ckpt.pt")
    if os.path.exists(fj): return json.load(open(fj))
    os.makedirs(od, exist_ok=True)
    d, nst, S = CFG["d"], len(STREAM), CFG["steps"]; sec0 = A["sec0"] or CFG["sec"]; secn = A["sec_new"] or CFG["sec"]
    Lmax = sec0 + secn * (nst - 1); lr = G4.lr_for(False, d)
    if os.path.exists(ck):
        C = torch.load(ck, weights_only=False, map_location=dev); m = C["m"].to(dev); hist, compute, st0, spent = C["hist"], C["compute"], C["st"], C["spent"]
        rng = np.random.default_rng(); rng.bit_generator.state = C["rng"]; torch.set_rng_state(C["trng"])
        print({"arm": arm, "seed": seed, "resumed_at_stage": STREAM[st0]}, flush=True)
    else:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = TS.Net(d, sec0, False, 1 / math.sqrt(2 * Lmax)).to(dev)
        for b in m.blocks:
            b.stage = 0
            if A["dend"]: b.gate = DendGate(d).to(dev)
        hist, compute, st0, spent = [], 0, 0, 0.0
    shared = [m.tok.weight, m.pos, *m.nf.parameters(), *m.head.parameters()]
    for st in range(st0, nst):
        t0 = time.time(); teacher = None
        if A["kd"] > 0 and st > 0:
            teacher = copy.deepcopy(m).eval()
            for p in teacher.parameters(): p.requires_grad_(False)
        if st > 0:
            for _ in range(secn):
                b = G4.new_block(d, dev, st, False)
                if A["dend"]: b.gate = DendGate(d).to(dev)
                m.blocks.append(b)
        new = [p for b in m.blocks if b.stage == st for p in b.parameters()]
        old = [p for b in m.blocks if b.stage < st for p in b.parameters()]
        for p in old: p.requires_grad_(A["old_lr"] > 0)
        for p in shared: p.requires_grad_(st == 0 or A["shared_lr"] > 0)
        groups = [dict(params=new, mult=1.0)]
        if st == 0: groups[0]["params"] = new + shared
        else:
            if A["shared_lr"] > 0: groups.append(dict(params=shared, mult=A["shared_lr"]))
            if A["old_lr"] > 0: groups.append(dict(params=old, mult=A["old_lr"]))
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), weight_decay=BS.C["wd"]); params = [p for g in groups for p in g["params"]]
        trainable = sum(t.w.numel() for b in m.blocks if (b.stage == st or A["old_lr"] > 0) for t in TS.mats(b))
        k = int(round(BS.C["batch"] * A["replay"])) if st > 0 else 0
        for s in range(S):
            sched = min(1, (s + 1) / CFG["warm"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / S)))
            for g in opt.param_groups: g["lr"] = lr * g["mult"] * sched
            x, y = G4.mixed(st, A["replay"], BS.C["batch"], rng, dev)
            out = G2.fwd(m, x); loss = F.cross_entropy(out.reshape(-1, 256), y.reshape(-1))
            if teacher is not None and k:
                with torch.no_grad(): tl = G2.fwd(teacher, x[-k:])
                loss = loss + A["kd"] * F.kl_div(F.log_softmax(out[-k:], -1), F.log_softmax(tl, -1), log_target=True, reduction="batchmean") / x.shape[1]
            if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at stage {st} step {s}")
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            if (s + 1) % 50 == 0: BS.check()
            if s + 1 == 20 and dev == "cuda" and not hist: print({"arm": arm, "seed": seed, "est_min_stage": round((time.time() - t0) / 20 * S / 60, 1)}, flush=True)
        if A["hybrid"]:                                   # the finished section becomes ternary
            for b in m.blocks:
                if b.stage == st: set_tern(b, True)
        compute += trainable * S; del teacher
        ev = G4.evaluate(m, dev); spent += time.time() - t0
        hist.append(dict(stage=st, domain=STREAM[st], blocks=len(m.blocks), trainable=trainable, val=ev, sec=round(spent, 1)))
        print({"arm": arm, "seed": seed, "stage": STREAM[st], "blocks": len(m.blocks), "mean": ev["mean"]}, flush=True)
        if st < nst - 1:
            torch.save(dict(m=m, hist=hist, compute=compute, st=st + 1, spent=spent, rng=rng.bit_generator.state, trng=torch.get_rng_state()), ck)
    res = G4.finish(arm, seed, hist, compute, spent, "grow"); res["cfg"] = dict(A, **{**CFG, "lr": lr})
    json.dump(res, open(fj, "w"), indent=1)
    if A.get("save"): torch.save(m, os.path.join(od, "model.pt"))     # kept for the condense test (condense.py)
    if os.path.exists(ck): os.remove(ck)
    return res

def summary():
    G4OUT = G4.OUT; G4.OUT = OUT
    try:
        rows = {}
        for f in glob.glob(os.path.join(G4OUT, "*", "final.json")) + glob.glob(os.path.join(OUT, "*", "final.json")):
            r = json.load(open(f)); rows.setdefault(r["arm"], []).append(r)
        f2 = lambda xs: "/".join(f"{x:.3f}" for x in xs)
        lines = ["scale-test follow-ups (8 subjects, d 384; bits per byte, lower is better; mean over seeds; growdepth4 arms included)",
                 f"{'arm':<24} {'mean':>7} {'newest':>7} {'forget':>7} {'per seed':<14} {'plastic':>7} {'min':>6} {'n':>2}"]
        for tag in sorted(rows, key=lambda t: np.mean([r["final"]["mean"] for r in rows[t]])):
            rs = sorted(rows[tag], key=lambda r: r["seed"]); f = lambda k: float(np.mean([k(r) for r in rs]))
            pl = f(lambda r: r["plasticity"]) if rs[0]["plasticity"] is not None else float("nan")
            lines.append(f"{tag:<24} {f(lambda r: r['final']['mean']):7.4f} {f(lambda r: r['final'][STREAM[-1]]):7.4f} {f(lambda r: r['mean_forgetting']):7.4f} "
                         f"{f2([r['mean_forgetting'] for r in rs]):<14} {pl:7.4f} {f(lambda r: r['train_sec']) / 60:6.1f} {len(rs):>2}")
        txt = "\n".join(lines); print(txt, flush=True); open(os.path.join(OUT, "summary.txt"), "w").write(txt)
    finally: G4.OUT = G4OUT

def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--arms", default=None, help="comma-separated subset of ARMS (2026-12-24: user trimmed the follow-ups to the most promising)")
    a = ap.parse_args(); dev = "cpu" if a.cpu else "cuda"
    if a.summary: os.makedirs(OUT, exist_ok=True); summary(); return
    G4.load_data(a.smoke); seeds = SEEDS
    if a.smoke:
        OUT = os.path.join(HERE, "smoke_grow6"); CFG.update(d=128, sec=1, steps=10); BS.C.update(eval_batches=1, batch=8); seeds = (0,)
    os.makedirs(OUT, exist_ok=True)
    for s in seeds:
        for arm in ([x for x in a.arms.split(",")] if a.arms else ARMS):
            while True:
                while os.path.exists(BS.FLAG): time.sleep(60)
                try: run(arm, s, dev); break
                except BS.TD.Paused: print("paused; GPU freed, waiting (resumes from the last finished stage)", flush=True)
                except Exception: traceback.print_exc(); print("FAILED", arm, s, flush=True); break
                finally:
                    if dev == "cuda": torch.cuda.empty_cache()
    if not a.smoke: summary()
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
