"""Ternary vs float across width and depth, with backprop measurements (queued 2026-12-20 at the user's request:
"run a ternary test schedule ... how it varies with width depth all combinations ... see the back prop vary to get the
equation", before Plan B).

The maths and its predictions P1-P7 are in MATH.md (checked by verify_math.py, 41/41). This file trains small byte-level
pre-norm transformers (ReLU MLP, learned positions, head dim 64) whose block matrices are float (fp) or ternary with one
absmean scale per 64 weights and a straight-through gradient (tern; the same rounding as quant_low real-tern). Token table,
positions, norms and output head stay float in both families. Data, batches and evaluation come from best_small (prose +
code + maths, ctx 128, batch 64, validation bits per byte).

Groups, run in this order (each run is resumable through its final.json):
  B  learning-rate sweep    L 4 blocks, d {128,256,512}, lr {1.25e-4 .. 8e-3} x2, fp/tern, 1000 steps          42 runs
  C  depth x branch scale    d 256, L {4,16,32}, alpha {1, 1/sqrt(2L)}, lr {0.5,1,2} x B-best(d256), 1000 steps  36 runs
  A  width x depth grid      d {128,256,512} x L {1,2,4,8,16,32}, alpha 1, lr = B-best(d), 2000 steps          36 runs
  D  seed repeats            iso-parameter diagonal (128,32) (256,8) (512,2) (256,4), seed 1, as A              8 runs
Per run: final validation bits per byte, a learning curve, and diagnostics at steps 0, 10, 100, 500 and the last step
(measured on a fixed probe batch): per-branch output gain, residual-stream variance, gradient norm at every residual
point, weight-gradient norms, per-matrix latent std / kurtosis / zero fraction / near-threshold fraction, and the
measured ternary flip fraction of the training step next to the prediction 2 phi(a) mean|dw| / sigma (P6).
One GPU job at a time (sequencer). Respects C:\\ttl\\PAUSED (a paused run restarts from scratch; runs are short).
"""
import argparse, glob, json, math, os, sys, time, traceback
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "best"))
import best_small as BS
OUT = os.path.join(HERE, "results"); G = 64
A_TH = 1 / math.sqrt(2 * math.pi); PHI_A = math.exp(-A_TH ** 2 / 2) / math.sqrt(2 * math.pi)
LRS_B = [1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3]
CFG = dict(widths=[128, 256, 512], depths=[1, 2, 4, 8, 16, 32], steps_short=1000, steps_long=2000, probe=16, warm=100)

def tern(w):
    X = w.reshape(-1, G); s = X.abs().mean(1, keepdim=True).clamp_min(1e-8)
    return (torch.round(X / s).clamp(-1, 1) * s).reshape(w.shape)

class TLin(nn.Module):
    def __init__(s, i, o, ternary):
        super().__init__(); s.w = nn.Parameter(torch.randn(o, i) / math.sqrt(i)); s.ternary = ternary
    def q(s): return s.w + (tern(s.w) - s.w).detach() if s.ternary else s.w
    def forward(s, x): return F.linear(x, s.q())

class RMS(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, x): return s.g * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

class Block(nn.Module):
    def __init__(s, d, ternary):
        super().__init__(); s.n1, s.n2, s.h = RMS(d), RMS(d), d // 64
        s.qkv, s.o = TLin(d, 3 * d, ternary), TLin(d, d, ternary); s.up, s.dn = TLin(d, 4 * d, ternary), TLin(4 * d, d, ternary)
    def attn(s, u):
        B, T, d = u.shape; q, k, v = s.qkv(u).view(B, T, 3, s.h, 64).permute(2, 0, 3, 1, 4)
        return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d))
    def mlp(s, u): return s.dn(torch.relu(s.up(u)))

class Net(nn.Module):
    def __init__(s, d, L, ternary, alpha):
        super().__init__(); s.alpha = alpha
        s.tok = nn.Embedding(256, d); nn.init.normal_(s.tok.weight, 0, 1)
        s.pos = nn.Parameter(torch.zeros(BS.C["ctx"], d)); s.blocks = nn.ModuleList(Block(d, ternary) for _ in range(L))
        s.nf = RMS(d); s.head = nn.Linear(d, 256, bias=False); nn.init.normal_(s.head.weight, 0, 1 / math.sqrt(d))
    def forward(s, x, rec=None):
        h = s.tok(x) + s.pos[: x.shape[1]]
        if rec is not None: h.retain_grad(); rec["h"].append(h)
        for b in s.blocks:
            for f, n in ((b.attn, b.n1), (b.mlp, b.n2)):
                y = f(n(h)); h = h + s.alpha * y
                if rec is not None: rec["y"].append(y.detach()); h.retain_grad(); rec["h"].append(h)
        return s.head(s.nf(h))

def mats(m): return [mod for mod in m.modules() if isinstance(mod, TLin)]

def diagnose(m, probe, dev):
    """Init/training-time statistics on a fixed probe batch (P1, P2 and the weight-distribution side of P6)."""
    x, y = probe; rec = {"h": [], "y": []}; m.zero_grad(set_to_none=True)
    loss = F.cross_entropy(m(x, rec).reshape(-1, 256), y.reshape(-1)); loss.backward()
    a = m.alpha; var = [h.detach().pow(2).mean().item() for h in rec["h"]]; gsq = [h.grad.pow(2).sum().item() for h in rec["h"]]
    gain = [yy.pow(2).mean().item() for yy in rec["y"]]          # c_b: branch output power for a unit-rms input
    pred_var = var[0] + sum(a * a * c for c in gain)
    pred_g = 1.0
    for b, c in enumerate(gain): pred_g *= 1 + a * a * c / var[b]
    W = []
    for t in mats(m):
        w = t.w.detach(); sd = w.std().item(); X = w.reshape(-1, G); s = X.abs().mean(1, keepdim=True)
        rel = (X.abs() - s / 2) / sd
        W.append(dict(sd=round(sd, 6), kurt=round(((w - w.mean()) ** 4).mean().item() / sd ** 4, 3),
                      zero=round((torch.round(X / s).clamp(-1, 1) == 0).float().mean().item(), 4),
                      near=round((rel.abs() < 0.05).float().mean().item(), 4), gnorm=round(t.w.grad.norm().item(), 6)))
    m.zero_grad(set_to_none=True)
    return dict(loss=round(loss.item(), 4), var=[round(v, 5) for v in var], gsq=[float(f"{g:.5g}") for g in gsq], gain=[round(c, 5) for c in gain],
                var_end_pred=round(pred_var, 4), var_end_meas=round(var[-1], 4), gratio_pred=round(pred_g, 4),
                gratio_meas=round(gsq[0] / gsq[-1], 4), mats=W, near_gauss=round(0.2 * PHI_A, 4))

def train(tag, d, L, ternary, alpha, lr, steps, seed, dev):
    od = os.path.join(OUT, tag); fj = os.path.join(od, "final.json")
    if os.path.exists(fj): return json.load(open(fj))
    os.makedirs(od, exist_ok=True); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = Net(d, L, ternary, alpha).to(dev); prng = np.random.default_rng(999); probe = BS.batch(BS.tr, CFG["probe"], prng, dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=BS.C["wd"])
    logs = sorted({0, 10, 100, 500, steps - 1} & set(range(steps))); diag, flips, curve = {}, {}, []; t0 = time.time(); bad = False
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1, (s + 1) / CFG["warm"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        if s in logs: diag[s] = diagnose(m, probe, dev)
        xb, yb = BS.batch(BS.tr, BS.C["batch"], rng, dev); loss = F.cross_entropy(m(xb).reshape(-1, 256), yb.reshape(-1))
        if not torch.isfinite(loss): bad = True; break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if s in logs and ternary:
            before = [(t.w.detach().clone(), torch.round(t.w.detach().reshape(-1, G) / t.w.detach().reshape(-1, G).abs().mean(1, keepdim=True)).clamp(-1, 1)) for t in mats(m)]
        opt.step()
        if s in logs and ternary:
            qm = qp = n = 0.0
            for (w0, c0), t in zip(before, mats(m)):
                w1 = t.w.detach(); X = w1.reshape(-1, G); c1 = torch.round(X / X.abs().mean(1, keepdim=True)).clamp(-1, 1)
                k = w1.numel(); qm += (c1 != c0).float().sum().item(); qp += 2 * PHI_A * (w1 - w0).abs().mean().item() / w0.std().item() * k; n += k
            flips[s] = dict(meas=round(qm / n, 6), pred=round(qp / n, 6))
        if (s + 1) % 50 == 0: BS.check()
        if s + 1 == 20 and dev == "cuda":
            print({"tag": tag, "est_min": round((time.time() - t0) / 20 * steps / 60, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}, flush=True)
        if (s + 1) % 500 == 0 and s + 1 < steps: curve.append([s + 1, BS.evaluate(m, lambda z: m(z), dev)["mean"]])
    ev = BS.evaluate(m, lambda z: m(z), dev) if not bad else {"mean": float("nan")}
    nblk = sum(t.w.numel() for t in mats(m))
    res = dict(tag=tag, d=d, L=L, ternary=ternary, alpha=alpha, lr=lr, steps=steps, seed=seed, diverged=bad, val_bpb=ev,
               block_params=nblk, train_sec=round(time.time() - t0, 1), curve=curve + [[steps, ev["mean"]]],
               diag={str(k): v for k, v in diag.items()}, flips={str(k): v for k, v in flips.items()})
    json.dump(res, open(fj, "w"), indent=1)
    print({k: res[k] for k in ("tag", "diverged", "block_params", "train_sec")} | {"bpb": ev["mean"]}, flush=True); return res

def fam(t): return "tern" if t else "fp"

def best_lr(ternary, d, out=None):
    """Best final bpb in group B for (family, width); log-quadratic refinement is done in analyse.py, not here."""
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(out or OUT, f"B_{fam(ternary)}_d{d}_lr*", "final.json"))]
    rows = [r for r in rows if not r["diverged"] and math.isfinite(r["val_bpb"]["mean"])]
    return min(rows, key=lambda r: r["val_bpb"]["mean"])["lr"] if rows else 1e-3

def plan():
    W, D = CFG["widths"], CFG["depths"]; S, Lg = CFG["steps_short"], CFG["steps_long"]; P = []
    for t in (False, True):
        for d in W:
            for lr in LRS_B: P.append(("B", lambda t=t, d=d, lr=lr: (f"B_{fam(t)}_d{d}_lr{lr:g}", d, 4, t, 1.0, lr, S, 0)))
    for t in (False, True):
        for L in (4, 16, 32) if len(D) > 2 else D:
            for an in ("1", "isqrt"):
                for mult in (0.5, 1, 2):
                    P.append(("C", lambda t=t, L=L, an=an, mult=mult: (f"C_{fam(t)}_L{L}_a{an}_m{mult:g}", W[1] if len(W) > 1 else W[0], L, t,
                              1.0 if an == "1" else 1 / math.sqrt(2 * L), mult * best_lr(t, W[1] if len(W) > 1 else W[0]), S, 0)))
    for t in (False, True):
        for d in W:
            for L in D: P.append(("A", lambda t=t, d=d, L=L: (f"A_{fam(t)}_d{d}_L{L}_s0", d, L, t, 1.0, best_lr(t, d), Lg, 0)))
    for t in (False, True):
        for d, L in ((128, 32), (256, 8), (512, 2), (256, 4)):
            if d in W and L in D: P.append(("D", lambda t=t, d=d, L=L: (f"A_{fam(t)}_d{d}_L{L}_s1", d, L, t, 1.0, best_lr(t, d), Lg, 1)))
    return P

def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--list", action="store_true"); a = ap.parse_args(); dev = "cpu" if a.cpu else "cuda"
    if a.smoke:
        OUT = os.path.join(HERE, "smoke"); CFG.update(widths=[128, 256], depths=[1, 2], steps_short=12, steps_long=24, probe=4)
        LRS_B[:] = [1e-3, 4e-3]; BS.C.update(eval_batches=1, batch=8)
    os.makedirs(OUT, exist_ok=True); P = plan()
    if a.list:
        from collections import Counter; print(Counter(g for g, _ in P), len(P)); return
    print(f"ternscale: {len(P)} runs, device {dev}", flush=True)
    for grp, spec in P:
        while True:
            while os.path.exists(BS.FLAG): time.sleep(60)
            try: train(*spec(), dev=dev); break
            except BS.TD.Paused: print("paused; GPU freed, waiting", flush=True)
            except Exception: traceback.print_exc(); print("FAILED", grp, flush=True); break
            finally:
                if dev == "cuda": torch.cuda.empty_cache()
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
