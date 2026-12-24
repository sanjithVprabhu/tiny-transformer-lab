"""The user's growing-depth ternary network as continual learning (approved 2026-12-20: "Yes ... I thought that was the
main thing"; runs after ternscale, before Plan B). Theory: Learning While Living ch. 10 and MATH.md.

Idea: a deep ternary residual network that OPENS a new section of blocks when new kinds of data arrive and mainly trains
the newest section. A section opens function-preserving: its output matrices (attention out, MLP down) start at exactly
0 (ternary has 0), its input matrices random, so h + f(h) = h at the moment of opening and gradients flow at once
(MATH / book section 10.1: W2 = 0 with random W1 learns; both 0 is stuck).

Stream: prose -> code -> maths (byte level, ctx 128, batch 64), 1500 steps per stage, AdamW restarted each stage.
Model: the ternscale Net (pre-norm, ReLU MLP, head dim 64), ternary block matrices, d 256, sections of 4 blocks.
Arms (seeds 0 and 1):
  joint            12 blocks, trained on all three domains mixed for the same 4500 steps   (upper bound, not continual)
  seq              12 blocks from the start, trained stage by stage                         (normal forgetting)
  seq-replay       as seq, 10% of each batch replayed from earlier stages
  grow-all         4 blocks, +4 per stage, everything keeps training                       (growth alone)
  grow-freeze      4 blocks, +4 per stage, earlier sections frozen (token table, norms and head keep training)
  grow-replay      grow-freeze + 10% replay
  grow-replay-isq  grow-replay with branch scale 1/sqrt(2 * 12) (the infinite-depth scaling ternscale found best at depth)
Measured after every stage: validation bits per byte on every domain (forgetting = rise above that domain's best),
trainable and total block weights, block-weight-steps of compute, training seconds.
Respects C:\\ttl\\PAUSED (a paused run restarts from scratch). Results in results_grow\\.
"""
import argparse, glob, json, math, os, sys, time, traceback
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ternscale as TS
BS = TS.BS
OUT = os.path.join(HERE, "results_grow")
STREAM = ["prose", "code", "maths"]
CFG = dict(d=256, sec=4, steps=1500, replay=0.1, warm=100)
ARMS = ["joint", "seq", "seq-replay", "grow-all", "grow-freeze", "grow-replay", "grow-replay-isq"]

def batch(domains, n, rng, dev):
    xs = []
    for _ in range(n):
        arr = BS.tr[domains[rng.integers(len(domains))]]; i = rng.integers(0, len(arr) - BS.C["ctx"] - 1)
        xs.append(torch.from_numpy(np.array(arr[i:i + BS.C["ctx"] + 1], dtype=np.int64)))
    x = torch.stack(xs).to(dev); return x[:, :-1], x[:, 1:]

def mixed(stage, replay, n, rng, dev):
    k = int(round(n * replay)) if stage > 0 and replay > 0 else 0
    x, y = batch([STREAM[stage]], n - k, rng, dev)
    if k:
        xo, yo = batch(STREAM[:stage], k, rng, dev); x, y = torch.cat([x, xo]), torch.cat([y, yo])
    return x, y

def new_block(d, dev):
    b = TS.Block(d, True).to(dev)
    with torch.no_grad(): b.o.w.zero_(); b.dn.w.zero_()          # function-preserving opening
    return b

def lr_for():
    try: return TS.best_lr(True, CFG["d"])
    except Exception: return 4e-3

def run(arm, seed, dev):
    od = os.path.join(OUT, f"{arm}_s{seed}"); fj = os.path.join(od, "final.json")
    if os.path.exists(fj): return json.load(open(fj))
    os.makedirs(od, exist_ok=True); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    nsec = len(STREAM); grow = arm.startswith("grow"); L0 = CFG["sec"] if grow else CFG["sec"] * nsec
    alpha = 1 / math.sqrt(2 * CFG["sec"] * nsec) if arm.endswith("isq") else 1.0
    m = TS.Net(CFG["d"], L0, True, alpha).to(dev); lr = lr_for(); replay = CFG["replay"] if "replay" in arm else 0.0
    hist, t0, compute = [], time.time(), 0
    for st in range(nsec):
        if grow and st > 0:
            for _ in range(CFG["sec"]): m.blocks.append(new_block(CFG["d"], dev))
            if "freeze" in arm or "replay" in arm:
                for b in list(m.blocks)[: st * CFG["sec"]]:
                    for p in b.parameters(): p.requires_grad_(False)
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=BS.C["wd"])
        trainable = sum(t.w.numel() for t in TS.mats(m) if t.w.requires_grad); total = sum(t.w.numel() for t in TS.mats(m))
        S = CFG["steps"]
        for s in range(S):
            for g in opt.param_groups: g["lr"] = lr * min(1, (s + 1) / CFG["warm"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / S)))
            if arm == "joint": x, y = batch(STREAM, BS.C["batch"], rng, dev)
            else: x, y = mixed(st, replay, BS.C["batch"], rng, dev)
            loss = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1))
            if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at stage {st} step {s}")
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            if (s + 1) % 50 == 0: BS.check()
            if st == 0 and s + 1 == 20 and dev == "cuda": print({"arm": arm, "seed": seed, "est_min_stage": round((time.time() - t0) / 20 * S / 60, 1)}, flush=True)
        compute += trainable * S
        ev = BS.evaluate(m, lambda z: m(z), dev)
        hist.append(dict(stage=st, domain=STREAM[st], blocks=len(m.blocks), trainable=trainable, total=total, val=ev, sec=round(time.time() - t0, 1)))
        print({"arm": arm, "seed": seed, "stage": STREAM[st], "blocks": len(m.blocks)} | {d: ev[d] for d in STREAM}, flush=True)
    best = {d: min(h["val"][d] for h in hist[STREAM.index(d):]) for d in STREAM}
    fin = hist[-1]["val"]; forget = {d: round(fin[d] - best[d], 4) for d in STREAM}
    res = dict(arm=arm, seed=seed, lr=lr, alpha=alpha, final=fin, forgetting=forget, mean_forgetting=round(float(np.mean([forget[d] for d in STREAM[:-1]])), 4),
               block_weight_steps=compute, history=hist, train_sec=round(time.time() - t0, 1))
    json.dump(res, open(fj, "w"), indent=1); return res

def summary():
    R = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, "*", "final.json"))]
    lines = ["growing-depth ternary, prose -> code -> maths (bits per byte, lower is better; mean over seeds)",
             f"{'arm':<16} {'prose':>7} {'code':>7} {'maths':>7} {'mean':>7} {'forget':>7} {'compute':>9}  seeds"]
    for arm in ARMS:
        rs = [r for r in R if r["arm"] == arm]
        if not rs: continue
        f = lambda key: np.mean([key(r) for r in rs])
        lines.append(f"{arm:<16} {f(lambda r: r['final']['prose']):7.4f} {f(lambda r: r['final']['code']):7.4f} {f(lambda r: r['final']['maths']):7.4f} "
                     f"{f(lambda r: r['final']['mean']):7.4f} {f(lambda r: r['mean_forgetting']):7.4f} {f(lambda r: r['block_weight_steps']) / 1e9:8.2f}G  {len(rs)}")
    lines.append("forget = mean rise above each earlier domain's best (prose, code); compute = trainable block weights x steps")
    txt = "\n".join(lines); print(txt, flush=True); open(os.path.join(OUT, "summary.txt"), "w").write(txt)

def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--summary", action="store_true"); a = ap.parse_args(); dev = "cpu" if a.cpu else "cuda"
    if a.summary: summary(); return
    seeds = (0, 1)
    if a.smoke:
        OUT = os.path.join(HERE, "smoke_grow"); CFG.update(d=128, sec=1, steps=15); BS.C.update(eval_batches=1, batch=8); seeds = (0,)
    os.makedirs(OUT, exist_ok=True)
    for s in seeds:
        for arm in ARMS:
            while True:
                while os.path.exists(BS.FLAG): time.sleep(60)
                try: run(arm, s, dev); break
                except BS.TD.Paused: print("paused; GPU freed, waiting", flush=True)
                except Exception: traceback.print_exc(); print("FAILED", arm, s, flush=True); break
                finally:
                    if dev == "cuda": torch.cuda.empty_cache()
    summary(); print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
