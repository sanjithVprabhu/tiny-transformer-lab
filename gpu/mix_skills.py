"""G2: adaptive data mixing on the 7-skill mixture at GPU scale (byte-level GPT trained from scratch).

Question: does the CPU result (hybrid mixing: 26% fewer steps to all skills >= 90%) hold for models 100-1000x bigger,
and does a plateau-aware rule beat it?

Arms (--arm), weights re-set every --every_k steps from held-out loss L_f of each skill, floor --floor:
  uniform : equal shares
  loss    : p ∝ L_f
  hybrid  : p ∝ L_f * (1 + relative drop since the last check)           (best on CPU)
  gated   : p ∝ L_f, only for skills whose loss fell > 2% over the last 4 checks; others get the floor
  hedge   : multiplicative weights rewarded by relative loss drop (failed on CPU: kept as the negative control)
  plateau : p ∝ L_f * (1 + rel. drop) + bonus for skills whose loss is still high but stalled (no drop > 2% over 4 checks
            and L_f above the median); a skill flagged unlearnable is excluded: its loss never fell below 95% of its start
            after --unlearnable_after steps
--noise adds the unlearnable 'noise' flavour (an 8th arm of the mix).
Metric: steps until every real skill >= 90% on unseen items (checked every --eval_every steps). Also logged: weights,
per-skill accuracy, per-skill finish step. Outputs results/g2_<size>_<arm>_<noise>_s<seed>/{config,metrics.jsonl,final}.json
"""
import argparse, json, os, time
import numpy as np, torch
from mix_text import GPT, SIZES
import skills as S

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="uniform", choices=["uniform", "loss", "hybrid", "gated", "hedge", "plateau"])
    ap.add_argument("--size", default="small", choices=list(SIZES)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", action="store_true"); ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--every_k", type=int, default=25); ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--floor", type=float, default=0.03)
    ap.add_argument("--unlearnable_after", type=int, default=1000); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    name = f"g2_{a.size}_{a.arm}_{'noise' if a.noise else 'clean'}_s{a.seed}"; od = os.path.join(a.out, name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    json.dump(vars(a), open(os.path.join(od, "config.json"), "w"), indent=1)
    train, test, held = S.make_sets(seed=0)
    FL = S.REAL + (["noise"] if a.noise else []); nf = len(FL)
    held_b = {f: S.enc_bytes(held[f], dev) for f in FL}
    model = GPT(**SIZES[a.size], ctx=64).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps)))
    w = np.ones(nf) / nf; hist = []; lw = np.zeros(nf); L0 = None; done = {}; log = open(os.path.join(od, "metrics.jsonl"), "w"); t0 = time.time(); hit = None
    for s in range(a.steps):
        if a.arm != "uniform" and s % a.every_k == 0:
            model.eval()
            with torch.no_grad(): L = np.array([S.masked_loss(model(held_b[f][0]), held_b[f][1], held_b[f][2]).item() for f in FL])
            model.train(); L0 = L.copy() if L0 is None else L0; prev = hist[-1] if hist else None; hist.append(L)
            rel = np.maximum(prev - L, 0) / np.maximum(prev, 1e-9) if prev is not None else np.zeros(nf)
            moving = (hist[-5] - L) / np.maximum(hist[-5], 1e-9) > 0.02 if len(hist) > 4 else np.ones(nf, bool)
            if a.arm == "loss": sc = L.copy()
            elif a.arm == "hybrid": sc = L * (1 + rel)
            elif a.arm == "gated": sc = np.where(moving, L, 0.0)
            elif a.arm == "hedge":
                if prev is not None: lw = lw + 10.0 * (prev - L) / np.maximum(prev, 1e-9)
                sc = np.exp(lw - lw.max())
            else:  # plateau
                unlearnable = (s >= a.unlearnable_after) & (L > 0.95 * L0)
                stalled = (~moving) & (L > np.median(L))
                sc = L * (1 + rel) * (1 + stalled); sc = np.where(unlearnable, 0.0, sc)
            if sc.sum() <= 0: sc = np.ones(nf)
            w = sc / sc.sum(); w = np.maximum(w, a.floor); w = w / w.sum()
        counts = rng.multinomial(a.batch, w); items = []
        for f, c in zip(FL, counts): items += [train[f][i] for i in rng.integers(0, len(train[f]), c)]
        inp, tgt, m = S.enc_bytes(items, dev)
        for g in opt.param_groups: g["lr"] = a.lr * sched(s)
        with S.amp(dev):
            loss = S.masked_loss(model(inp).float(), tgt, m)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (s + 1) % a.eval_every == 0:
            model.eval(); acc = {f: S.accuracy_bytes(model, test[f], dev) for f in S.REAL}; model.train()
            for f, v in acc.items():
                if v >= 0.9 and f not in done: done[f] = s + 1
            row = {"step": s + 1, "loss": round(loss.item(), 4), "acc": acc, "weights": dict(zip(FL, np.round(w, 3).tolist())), "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(row) + "\n"); log.flush(); print(name, row["step"], round(loss.item(), 3), {k: round(v, 2) for k, v in acc.items()}, flush=True)
            if min(acc.values()) >= 0.9: hit = s + 1; break
    json.dump({"hit": hit, "done_at": done, "steps_run": s + 1, "params": sum(p.numel() for p in model.parameters()), "sec": round(time.time() - t0, 1)},
              open(os.path.join(od, "final.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
