"""Full exploration of the user's growing-depth ternary network (approved 2026-12-21: "First let us fully explore this
path and only then move to plan B"). Follows growdepth.py (results_grow): same model, data stream, steps and metrics.

Questions:
  Q1 replay amount  : forgetting vs replay share for growth and for the normal network (5%, 20%; 10% is in results_grow)
  Q2 fair compute   : normal network + 10% replay given the SAME compute as growth (500 steps per stage = 14.2G)
  Q3 classic method : EWC (curvature springs, no replay), two strengths
  Q4 the new-skill weakness (plasticity), with 10% replay:
       slow   old sections keep learning at 1/10 learning rate instead of frozen
       sec8   new sections of 8 blocks instead of 4
       inter  new blocks are inserted between the old sections (new capacity at several depths), not only at the end
       gate   every new block has a learned per-token gate (starts half open), so it can stay silent on old data
       frzall token table, positions, norms and head are frozen too after stage 1 (tests the shared-parameter leak)
       isq+slow  infinite-depth scaling combined with slow
  Q5 gate alone     : gated growth without replay
Metrics (as growdepth): final bits per byte on every domain, forgetting, compute (trainable block weights x steps), plus
plasticity = how well each new domain is learned right after its own stage (lower is better).
Seeds 0 and 1. One GPU job at a time; respects C:\\ttl\\PAUSED. Results in results_grow2\\.
"""
import argparse, copy, glob, json, math, os, sys, time, traceback
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import growdepth as GD
TS, BS = GD.TS, GD.BS
OUT = os.path.join(HERE, "results_grow2"); STREAM = GD.STREAM
CFG = dict(d=256, sec=4, steps=1500, warm=100)
BASE = dict(mode="grow", replay=0.1, isq=False, old_lr=0.0, frz_shared=False, place="end", gate=False, sec_new=None, steps=None, ewc=0.0, tern=True, push=1.0, kd=0.0, wave=False)
ARMS = {
    "seq-r05": dict(mode="seq", replay=0.05), "seq-r20": dict(mode="seq", replay=0.2),
    "grow-r05": dict(replay=0.05), "grow-r20": dict(replay=0.2),
    "seq-r10-c3": dict(mode="seq", replay=0.1, steps=500),
    "seq-ewc0.1": dict(mode="seq", replay=0.0, ewc=0.1), "seq-ewc1": dict(mode="seq", replay=0.0, ewc=1.0),
    "grow-r10-slow": dict(old_lr=0.1), "grow-r10-sec8": dict(sec_new=8), "grow-r10-inter": dict(place="inter"),
    "grow-r10-gate": dict(gate=True), "grow-r10-frzall": dict(frz_shared=True), "grow-r10-isq-slow": dict(isq=True, old_lr=0.1),
    "grow-gate": dict(replay=0.0, gate=True),
    # added after the literature review (2026-12-21): float twins (what does ternary itself add?), LLaMA-Pro-style float
    # interleaved expansion, and a third seed on the key arms of results_grow
    "seq-r10-float": dict(mode="seq", tern=False), "grow-r10-float": dict(tern=False), "grow-r10-inter-float": dict(tern=False, place="inter"),
    "seq-r10": dict(mode="seq"), "grow-r10": dict(), "grow-r10-isq": dict(isq=True),
}
SEEDS = {"seq-r10": (2,), "grow-r10": (2,), "grow-r10-isq": (2,)}   # seeds 0 and 1 of these are in results_grow

def fwd(m, x):
    h = m.tok(x) + m.pos[: x.shape[1]]
    for b in m.blocks:
        for f, n in ((b.attn, b.n1), (b.mlp, b.n2)):
            u = n(h); y = f(u)
            if getattr(b, "gate", None) is not None: y = y * torch.sigmoid(b.gate(u))
            h = h + m.alpha * y
    return m.head(m.nf(h))

def wave_digits(m):
    """Byte-level version of the wave/helix number embedding: the 10 digit bytes get helix features (period 10 and 5
    on cos/sin pairs, plus a linear ramp) in their first 5 dimensions, at the same scale as the random rows."""
    with torch.no_grad():
        k = torch.arange(10, dtype=torch.float32, device=m.tok.weight.device)
        f = torch.stack([torch.cos(2 * math.pi * k / 10), torch.sin(2 * math.pi * k / 10), torch.cos(2 * math.pi * k / 5),
                         torch.sin(2 * math.pi * k / 5), (k - 4.5) / 2.87], 1) * math.sqrt(2)
        m.tok.weight[48:58, :5] = f

def new_block(d, dev, stage, gate, tern=True):
    b = TS.Block(d, tern).to(dev); b.stage = stage
    with torch.no_grad(): b.o.w.zero_(); b.dn.w.zero_()          # function-preserving opening
    if gate:
        b.gate = nn.Linear(d, 1).to(dev); nn.init.zeros_(b.gate.weight); nn.init.zeros_(b.gate.bias)
    return b

def run(arm, seed, dev):
    A = dict(BASE, **ARMS[arm]); od = os.path.join(OUT, f"{arm}_s{seed}"); fj = os.path.join(od, "final.json")
    if os.path.exists(fj): return json.load(open(fj))
    os.makedirs(od, exist_ok=True); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    d, sec, S = CFG["d"], CFG["sec"], A["steps"] or CFG["steps"]; nst = len(STREAM); grow = A["mode"] == "grow"
    sec_new = A["sec_new"] or sec; Lmax = sec + sec_new * (nst - 1) if grow else sec * nst
    # branch scale: isq True = 1/sqrt(2 Lmax) (infinite-depth rule), "L" = 1/(2 Lmax); push multiplies it (push-matched float)
    alpha = (1 / math.sqrt(2 * Lmax) if A["isq"] is True else 1 / (2 * Lmax) if A["isq"] == "L" else 1.0) * A.get("push", 1.0)
    m = TS.Net(d, sec if grow else sec * nst, A["tern"], alpha).to(dev)
    if A.get("wave"): wave_digits(m)
    for b in m.blocks:
        b.stage = 0
        if A["gate"] and grow: pass          # the first section is always on; gates only on opened sections
    lr = GD.lr_for(); hist, t0, compute = [], time.time(), 0; ewc_F, ewc_ref = None, None
    ck, st0 = os.path.join(od, "ckpt.pt"), 0      # per-subject checkpoint (added 2026-12-23 after the power losses)
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False, map_location=dev)
        m, hist, compute, ewc_F, ewc_ref, st0 = c["m"], c["hist"], c["compute"], c["ewc_F"], c["ewc_ref"], c["st"]
        rng.bit_generator.state = c["rng"]; torch.set_rng_state(c["trng"]); t0 -= c["spent"]
        print({"arm": arm, "seed": seed, "resumed_at_stage": st0}, flush=True)
    shared = [m.tok.weight, m.pos, *m.nf.parameters(), *m.head.parameters()]
    for st in range(st0, nst):
        teacher = None
        if A.get("kd", 0) > 0 and st > 0:        # the model as it was after the previous stage teaches old behaviour on replay
            teacher = copy.deepcopy(m).eval()
            for p in teacher.parameters(): p.requires_grad_(False)
        if grow and st > 0:
            new = [new_block(d, dev, st, A["gate"], A["tern"]) for _ in range(sec_new)]
            if A["place"] == "end":
                for b in new: m.blocks.append(b)
            else:                                   # spread the new blocks evenly between the existing ones
                n = len(m.blocks)
                for j, b in enumerate(new): m.blocks.insert(round((j + 1) * n / sec_new) + j, b)
            if A["frz_shared"]:
                for p in shared: p.requires_grad_(False)
        groups, old = [], []
        for b in m.blocks:
            ps = list(b.parameters())
            if grow and b.stage < st:
                if A["old_lr"] > 0: old += ps
                else:
                    for p in ps: p.requires_grad_(False)
        newp = [p for b in m.blocks if not (grow and b.stage < st) for p in b.parameters()]
        sh = [p for p in shared if p.requires_grad]
        groups.append(dict(params=newp + sh, mult=1.0))
        if old: groups.append(dict(params=old, mult=A["old_lr"]))
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), weight_decay=BS.C["wd"])
        params = [p for g in groups for p in g["params"]]
        trainable = sum(t.w.numel() for b in m.blocks if not (grow and b.stage < st and A["old_lr"] == 0) for t in TS.mats(b))
        for s in range(S):
            sched = min(1, (s + 1) / CFG["warm"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / S)))
            for g in opt.param_groups: g["lr"] = lr * g["mult"] * sched
            x, y = GD.mixed(st, A["replay"], BS.C["batch"], rng, dev)
            out = fwd(m, x); loss = F.cross_entropy(out.reshape(-1, 256), y.reshape(-1))
            k = int(round(BS.C["batch"] * A["replay"]))
            if teacher is not None and k:
                with torch.no_grad(): tl = fwd(teacher, x[-k:])
                loss = loss + A["kd"] * F.kl_div(F.log_softmax(out[-k:], -1), F.log_softmax(tl, -1), log_target=True, reduction="batchmean") / x.shape[1]
            if ewc_F is not None:
                loss = loss + A["ewc"] / 2 * sum((f * (p - r) ** 2).sum() for p, f, r in zip(m.parameters(), ewc_F, ewc_ref))
            if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at stage {st} step {s}")
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            if (s + 1) % 50 == 0: BS.check()
            if st == 0 and s + 1 == 20 and dev == "cuda": print({"arm": arm, "seed": seed, "est_min_stage": round((time.time() - t0) / 20 * S / 60, 1)}, flush=True)
        compute += trainable * S
        if A["ewc"] > 0 and st < nst - 1:        # online EWC: add this stage's diagonal Fisher (normalised to mean 1), re-anchor
            Fs = [torch.zeros_like(p) for p in m.parameters()]
            for _ in range(20):
                x, y = GD.batch([STREAM[st]], BS.C["batch"], rng, dev); m.zero_grad(set_to_none=True)
                F.cross_entropy(fwd(m, x).reshape(-1, 256), y.reshape(-1)).backward()
                for f, p in zip(Fs, m.parameters()):
                    if p.grad is not None: f += p.grad.detach() ** 2
            mean = torch.cat([f.flatten() for f in Fs]).mean().clamp_min(1e-20)
            Fs = [f / mean for f in Fs]; ewc_F = Fs if ewc_F is None else [a + b for a, b in zip(ewc_F, Fs)]
            ewc_ref = [p.detach().clone() for p in m.parameters()]; m.zero_grad(set_to_none=True)
        ev = BS.evaluate(m, lambda z: fwd(m, z), dev)
        hist.append(dict(stage=st, domain=STREAM[st], blocks=len(m.blocks), trainable=trainable, val=ev, sec=round(time.time() - t0, 1)))
        print({"arm": arm, "seed": seed, "stage": STREAM[st], "blocks": len(m.blocks)} | {k: ev[k] for k in STREAM}, flush=True)
        if st < nst - 1:
            torch.save(dict(m=m, hist=hist, compute=compute, ewc_F=ewc_F, ewc_ref=ewc_ref, st=st + 1, spent=time.time() - t0,
                            rng=rng.bit_generator.state, trng=torch.get_rng_state()), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    res = finish(arm, seed, hist, compute, t0); res["cfg"] = A; json.dump(res, open(fj, "w"), indent=1)
    if os.path.exists(ck): os.remove(ck)
    return res

def finish(arm, seed, hist, compute, t0):
    best = {d: min(h["val"][d] for h in hist[STREAM.index(d):]) for d in STREAM}; fin = hist[-1]["val"]
    forget = {d: round(fin[d] - best[d], 4) for d in STREAM}
    plast = round(float(np.mean([hist[i]["val"][STREAM[i]] for i in range(len(STREAM))])), 4)
    return dict(arm=arm, seed=seed, final=fin, forgetting=forget, mean_forgetting=round(float(np.mean([forget[d] for d in STREAM[:-1]])), 4),
                plasticity=plast, block_weight_steps=compute, history=hist, train_sec=round(time.time() - t0, 1))

def summary():
    rows = {}
    for f in glob.glob(os.path.join(GD.OUT, "*", "final.json")) + glob.glob(os.path.join(OUT, "*", "final.json")):
        r = json.load(open(f)); r.setdefault("plasticity", round(float(np.mean([h["val"][h["domain"]] for h in r["history"]])), 4))
        tag = {"seq-replay": "seq-r10", "grow-replay": "grow-r10", "grow-replay-isq": "grow-r10-isq"}.get(r["arm"], r["arm"])
        if tag in ("joint", "seq", "grow-all", "grow-freeze") and r in rows.get(tag, []): continue
        rows.setdefault(tag, []).append(r)
    lines = ["growing-depth exploration (bits per byte, lower is better; mean over seeds; forgetting per seed in brackets)",
             f"{'arm':<22} {'mean':>7} {'maths':>7} {'forget':>7} {'per seed':<22} {'plastic':>7} {'compute':>8} {'min':>5}"]
    for tag in sorted(rows, key=lambda t: np.mean([r["final"]["mean"] for r in rows[t]])):
        rs = rows[tag]; f = lambda k: np.mean([k(r) for r in rs])
        lines.append(f"{tag:<22} {f(lambda r: r['final']['mean']):7.4f} {f(lambda r: r['final']['maths']):7.4f} {f(lambda r: r['mean_forgetting']):7.4f} "
                     f"{'/'.join(f'{r['mean_forgetting']:.3f}' for r in sorted(rs, key=lambda r: r['seed'])):<22} {f(lambda r: r['plasticity']):7.4f} {f(lambda r: r['block_weight_steps']) / 1e9:7.1f}G {f(lambda r: r['train_sec']) / 60:5.1f}")
    lines.append("plastic = mean bpb on each domain right after its own stage (how well new skills are learned); min = measured training minutes")
    txt = "\n".join(lines); print(txt, flush=True); open(os.path.join(OUT, "summary.txt"), "w").write(txt)

def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--summary", action="store_true"); a = ap.parse_args(); dev = "cpu" if a.cpu else "cuda"
    if a.summary: summary(); return
    seeds = (0, 1, 2)
    if a.smoke:
        OUT = os.path.join(HERE, "smoke_grow2"); CFG.update(d=128, sec=1, steps=12); BS.C.update(eval_batches=1, batch=8); seeds = (0,)
    os.makedirs(OUT, exist_ok=True)
    for s in seeds:
        for arm in ARMS:
            if not a.smoke and s not in SEEDS.get(arm, (0, 1)): continue
            while True:
                while os.path.exists(BS.FLAG): time.sleep(60)
                try: run(arm, s, dev); break
                except BS.TD.Paused: print("paused; GPU freed, waiting", flush=True)
                except Exception: traceback.print_exc(); print("FAILED", arm, s, flush=True); break
                finally:
                    if dev == "cuda": torch.cuda.empty_cache()
    if not a.smoke: summary()
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
