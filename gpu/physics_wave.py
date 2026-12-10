"""G12: physics / wave-function constraints as training rules (a + b mod p, the G7/G8 testbed).

Idea under test: keep the model inside a "frequency band", like a wave function with boundary conditions,
so that training has fewer ways to go wrong. Every arm changes only how the embedding table E (p rows,
one per number 0..p-1) or the first weight matrix is written; the rest of the network is the same.

  R           free embedding (control)
  ring-L1     E written as waves on a RING (periodic boundary: e^{2 pi i k a/p}), plus pressure to use few waves
              (group lasso over frequencies). The number line of a + b mod p IS a ring, so this is the matching boundary.
  box-L1      E written as standing waves in a BOX (fixed ends: sin(pi n (a+1)/(p+1)), a particle-in-a-box basis), same
              pressure. Same idea, wrong boundary condition for this task: tests whether the boundary matters.
  band-low    ring waves, but only the 8 lowest frequencies exist (a fixed low band: the "ground states")
  kinetic     free E plus a kinetic-energy penalty sum_k k^2 |c_k|^2 (Schrodinger's kinetic term, = smoothness along a):
              favours slow waves
  wave-init   free E, but it STARTS as a few random ring waves (in-band start, no constraint afterwards)
  sphere      every embedding row normalised to length 1 (times one learned scale): the wave-function normalisation
  unitary     the first weight matrix kept orthogonal (norm-preserving, like quantum time evolution)
  ring-sphere ring-L1 and sphere together
  adaptive    free E; waves that stay weak and stop growing are dropped one by one as training goes (adaptive_band.py)
  collapse    free E until step --collapse_at, then "measured": its K strongest ring frequencies are kept (E projected onto them)
              and training continues inside that band only (find the boundary condition, then lock it in)
--pen adds the output-size penalty (pen * mean logit^2), the strongest baseline so far.
Records test accuracy every 100 steps and snapshots of E (for the geometry analysis, embed_geometry.py).
Output: results/g12_<arm>_pen<pen>_p<p>_s<seed>/{final.json, emb.npz}
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
import torch.nn.utils.parametrizations as PZ

ARMS = ["R", "ring-L1", "box-L1", "band-low", "kinetic", "wave-init", "sphere", "unitary", "ring-sphere", "collapse", "adaptive"]

class Net(nn.Module):
    def __init__(s, arm, p, seed, d=64, h=128, K=5):
        super().__init__(); torch.manual_seed(seed); s.arm, s.p = arm, p
        a = torch.arange(p, dtype=torch.float64)
        s.collapsed = False; s.K = K
        if arm in ("ring-L1", "band-low", "ring-sphere", "kinetic", "wave-init", "collapse", "adaptive"):
            K = (p + 1) // 2; k = torch.arange(K, dtype=torch.float64)
            s.register_buffer("B", torch.cat([torch.cos(2 * np.pi * a[:, None] * k[None] / p), torch.sin(2 * np.pi * a[:, None] * k[None, 1:] / p)], 1).float())  # (p, p) real ring basis
            s.register_buffer("kk", torch.cat([k, k[1:]]).float())                                                                                                   # frequency of each column
        elif arm == "box-L1":
            n = torch.arange(1, p + 1, dtype=torch.float64)
            s.register_buffer("B", torch.sin(np.pi * n[None] * (a[:, None] + 1) / (p + 1)).float() * np.sqrt(2 / (p + 1)))                                         # (p, p) box basis
            s.register_buffer("kk", (n / 2).float())
        if arm in ("ring-L1", "box-L1", "band-low", "ring-sphere"):
            s.c = nn.Parameter(torch.randn(p, d) / np.sqrt(d))          # one coefficient row per wave
            if arm == "band-low": s.register_buffer("mask", (s.kk <= 8).float()[:, None])
        else:
            E = torch.randn(p, d) / np.sqrt(d)
            if arm == "wave-init":
                g = torch.Generator().manual_seed(seed); cols = torch.randperm(p, generator=g)[:10]
                E = s.B[:, cols] @ torch.randn(10, d, generator=g); E = E / E.norm(dim=1, keepdim=True).mean()
            s.E = nn.Parameter(E)
            if arm == "collapse": s.c = nn.Parameter(torch.zeros(p, d)); s.register_buffer("mask", torch.zeros(p, 1))
        if arm in ("sphere", "ring-sphere"): s.scale = nn.Parameter(torch.tensor(1.0))
        s.W1 = nn.Linear(2 * d, h, bias=False); nn.init.normal_(s.W1.weight, 0, 1 / np.sqrt(2 * d))
        if arm == "unitary": PZ.orthogonal(s.W1)
        s.W2 = nn.Parameter(torch.randn(h, p) / np.sqrt(h))
    def emb(s):
        if s.arm == "collapse": E = s.B @ (s.c * s.mask) if s.collapsed else s.E
        elif hasattr(s, "c"):
            c = s.c * s.mask if s.arm == "band-low" else s.c; E = s.B @ c
        else: E = s.E
        if s.arm in ("sphere", "ring-sphere"): E = s.scale * E / E.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return E
    @torch.no_grad()
    def collapse(s, mode="measured", seed=0):
        c = torch.linalg.lstsq(s.B, s.E).solution; pw = torch.zeros(int(s.kk.max()) + 1, device=c.device)
        pw.index_add_(0, s.kk.long(), (c ** 2).sum(1)); pw[0] = 0; keep = pw.argsort(descending=True)[:s.K]
        if mode == "random": keep = (torch.randperm(len(pw) - 1, generator=torch.Generator().manual_seed(seed))[:s.K] + 1).to(c.device)   # control: K random frequencies
        if mode == "weakest": keep = pw[1:].argsort()[:s.K] + 1                                                                              # control: the K weakest
        s.mask.copy_(torch.isin(s.kk.long(), keep).float()[:, None]); s.c.copy_(c); s.collapsed = True; return keep.tolist()
    def reg(s):
        if s.arm in ("ring-L1", "box-L1", "ring-sphere"): return s.c.norm(dim=1).sum()               # few waves
        if s.arm == "kinetic":
            c = torch.linalg.lstsq(s.B, s.E).solution; return (s.kk[:, None] ** 2 * c ** 2).sum() / s.p ** 2   # kinetic energy
        return torch.zeros((), device=s.W2.device)
    def forward(s, a, b):
        E = s.emb(); x = s.W1(torch.cat([E[a], E[b]], -1)); return (x * x) @ s.W2

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default="ring-L1", choices=ARMS); ap.add_argument("--p", type=int, default=59)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pen", type=float, default=0.0); ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=64); ap.add_argument("--collapse_at", type=int, default=500); ap.add_argument("--warmup", type=int, default=200); ap.add_argument("--check", type=int, default=100); ap.add_argument("--cover", type=float, default=0.9); ap.add_argument("--patience", type=int, default=3); ap.add_argument("--K", type=int, default=5); ap.add_argument("--collapse_mode", default="measured", choices=["measured", "random", "weakest"])
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--snap_every", type=int, default=100); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = os.path.join(a.out, f"g12_{a.arm}" + (f"{a.collapse_at}" + ("" if a.collapse_mode == "measured" else a.collapse_mode) if a.arm == "collapse" else f"-c{a.cover}p{a.patience}" if a.arm == "adaptive" else "") + f"_pen{a.pen}_p{a.p}" + (f"_d{a.d}" if a.d != 64 else "") + f"_s{a.seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    g = torch.Generator().manual_seed(a.seed); A, B = torch.meshgrid(torch.arange(a.p), torch.arange(a.p), indexing="ij"); A, B = A.ravel().to(dev), B.ravel().to(dev)
    Y = (A + B) % a.p; idx = torch.randperm(a.p * a.p, generator=g).to(dev); n = int(0.4 * a.p * a.p); tr, te = idx[:n], idx[n:]
    net = Net(a.arm, a.p, a.seed, d=a.d, h=2 * a.d, K=a.K).to(dev); kept = None
    if a.arm == "adaptive":
        from adaptive_band import AdaptiveBand
        band = AdaptiveBand(net.B, net.kk, warmup=a.warmup, check=a.check, cover=a.cover, patience=a.patience); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    hit = None; t0 = time.time(); acc = 0.0; curve, snaps = [], []
    for s in range(a.steps):
        if a.arm == "collapse" and s == a.collapse_at: kept = net.collapse(a.collapse_mode, a.seed)
        lo = net(A[tr], B[tr]); loss = nn.functional.cross_entropy(lo, Y[tr]) + a.pen * (lo ** 2).mean() + a.lam * net.reg()
        opt.zero_grad(); loss.backward(); opt.step()
        if a.arm == "adaptive": band.step(net.E.data, s + 1); band.project(net.E.data)
        if (s + 1) % a.snap_every == 0:
            with torch.no_grad():
                acc = (net(A[te], B[te]).argmax(-1) == Y[te]).float().mean().item(); curve.append([s + 1, round(acc, 4)]); snaps.append(net.emb().detach().cpu().numpy().astype(np.float32))
            if acc >= 0.99:
                hit = hit or s + 1
                if s + 1 >= hit + 1000: break        # keep 1000 steps past the click so the settled geometry is recorded too
    if not snaps:   # run shorter than one snapshot interval
        with torch.no_grad(): acc = (net(A[te], B[te]).argmax(-1) == Y[te]).float().mean().item(); curve.append([s + 1, round(acc, 4)]); snaps.append(net.emb().detach().cpu().numpy().astype(np.float32))
    np.savez_compressed(os.path.join(od, "emb.npz"), E=np.stack(snaps), steps=np.array([c[0] for c in curve]), acc=np.array([c[1] for c in curve]))
    res = {"arm": a.arm, "pen": a.pen, "p": a.p, "seed": a.seed, "hit": hit, "final_test_acc": acc, "steps_run": s + 1, "sec": round(time.time() - t0, 1), "d": a.d, "kept_freqs": band.kept() if a.arm == "adaptive" else kept, "band_log": band.log if a.arm == "adaptive" else None, "curve": curve}
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

if __name__ == "__main__":
    main()
