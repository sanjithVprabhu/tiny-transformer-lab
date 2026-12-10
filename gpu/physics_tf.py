"""G13: wave / boundary-condition priors on a transformer's digit embeddings, and sphere-normalised embeddings.

The tiny transformer of G5/G9 (real, SwiGLU) reads arithmetic one character at a time. The ten digit characters
'0'..'9' have a natural order, and in addition each digit column works mod 10 (a carry wraps 9 -> 0), so the digits
sit on a RING. Arms:
  free     ordinary embedding table (control)
  ring     the ten digit rows written as waves on a ring of 10 (periodic boundary) + pressure to use few waves
  box      the ten digit rows written as standing waves in a box (fixed ends) + the same pressure
  sphere   every embedding row normalised to length 1 times one learned scale (all 256 characters), as in nGPT
Tasks: plain addition (3-digit, carries) and a + b mod 97 (written in digits).
Metric: steps to 95% and 99% test accuracy (every 250 steps). Saves digit-embedding snapshots for embed_geometry.py.
Output: results/g13_<task>_<arm>_d<d>_s<seed>/{final.json, emb.npz}
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
import torch.nn.utils.parametrize as P
from complex_full import build, make_task
import skills as S

DIG = slice(48, 58)

class Digits(nn.Module):
    """Parametrisation of the token table: the digit rows come from a wave basis."""
    def __init__(s, mode, d):
        super().__init__(); s.mode = mode; a = torch.arange(10, dtype=torch.float64)
        if mode == "ring":
            k = torch.arange(6, dtype=torch.float64)
            Bm = torch.cat([torch.cos(2 * np.pi * a[:, None] * k[None] / 10), torch.sin(2 * np.pi * a[:, None] * k[None, 1:5] / 10)], 1)   # 10 x 10
        else:
            n = torch.arange(1, 11, dtype=torch.float64); Bm = torch.sin(np.pi * n[None] * (a[:, None] + 1) / 11) * np.sqrt(2 / 11)
        s.register_buffer("B", Bm.float()); s.c = nn.Parameter(torch.linalg.lstsq(Bm, torch.randn(10, d, dtype=torch.float64) * 0.02).solution.float())
    def forward(s, W):
        W = W.clone(); W[DIG] = s.B @ s.c; return W

class Sphere(nn.Module):
    def __init__(s): super().__init__(); s.scale = nn.Parameter(torch.tensor(1.0))
    def forward(s, W): return s.scale * W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", default="plain", choices=["plain", "modadd"])
    ap.add_argument("--arm", default="ring", choices=["free", "ring", "box", "sphere"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=64); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--lam", type=float, default=1e-3); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    od = os.path.join(a.out, f"g13_{a.task}_{a.arm}_d{a.d}_s{a.seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    train, test = make_task(a.task, seed=0); model = build("real-swiglu", a.d, a.layers, a.heads).to(dev)
    if a.arm in ("ring", "box"): pz = Digits(a.arm, model.tok.weight.shape[1]).to(dev); P.register_parametrization(model.tok, "weight", pz)
    if a.arm == "sphere": P.register_parametrization(model.tok, "weight", Sphere().to(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd); t0 = time.time()
    hit95 = hit99 = None; curve, snaps = [], []
    for s in range(a.steps):
        inp, tgt, m = S.enc_bytes([train[i] for i in rng.integers(0, len(train), a.batch)], dev)
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / 200)
        with S.amp(dev): lo = model(inp)
        loss = S.masked_loss(lo.float(), tgt, m)
        if a.arm in ("ring", "box"): loss = loss + a.lam * pz.c.norm(dim=1).sum()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (s + 1) % a.eval_every == 0:
            model.eval(); acc = S.accuracy_bytes(model, test[:500], dev, max_new=8); model.train(); curve.append([s + 1, acc])
            with torch.no_grad(): snaps.append(model.tok.weight[DIG].detach().float().cpu().numpy())
            hit95 = hit95 or (s + 1 if acc >= 0.95 else None); hit99 = hit99 or (s + 1 if acc >= 0.99 else None)
            if hit99 and s + 1 >= hit99 + 1000: break
    with torch.no_grad(): full = model.tok.weight.detach().float().cpu().numpy()
    np.savez_compressed(os.path.join(od, "emb.npz"), E=np.stack(snaps), steps=np.array([c[0] for c in curve]), acc=np.array([c[1] for c in curve]), full=full)
    res = {"task": a.task, "arm": a.arm, "seed": a.seed, "hit95": hit95, "hit99": hit99, "final_test_acc": curve[-1][1], "steps_run": s + 1, "sec": round(time.time() - t0, 1), "curve": curve}
    torch.save(model.state_dict(), os.path.join(od, "model.pt"))   # for infer_bench.py
    json.dump({"kind": "physics_tf", "task": a.task, "arm": a.arm, "d": a.d, "layers": a.layers, "heads": a.heads, "seed": a.seed}, open(os.path.join(od, "config.json"), "w"))
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

if __name__ == "__main__":
    main()
