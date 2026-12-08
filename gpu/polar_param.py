"""G6: does the way a complex embedding is parametrised change how fast a network learns modular addition?

Network: the complex z^2 network of the CPU study (cpu_lab/exp_complex.py), which learned a + b mod 59 about 3x faster than
real networks. Only the number embeddings' parametrisation changes (the two linear layers stay Cartesian complex):
  cart    E = a + ib                      (the CPU study's version)
  polar   E = r e^{i theta}              (r, theta learned; theta wraps every 2 pi and is undefined at r = 0)
  unit    E = r (a + ib) / |a + ib|      (magnitude r and a direction on the circle, no wrap-around: the '(r, cos, sin)' view)
  phase   E = e^{i theta}                (phase only, magnitude fixed at 1)
Full-batch AdamW (lr 1e-3, weight decay 1.0), 40% of the p^2 pairs for training, up to --steps.
Metric: steps until test accuracy >= 99%; also embedding magnitude spread and how often magnitudes approach 0.
Output: results/g6_<param>_p<p>_s<seed>/final.json
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn

class Net(nn.Module):
    def __init__(s, param, p, d=45, h=90, seed=0):
        super().__init__(); torch.manual_seed(seed); s.param = param
        c = lambda *sh, sc: nn.Parameter(torch.complex(torch.randn(*sh), torch.randn(*sh)) * sc / np.sqrt(2))
        if param == "cart": s.E = c(p, d, sc=1 / np.sqrt(d))
        elif param in ("polar", "phase"):
            s.theta = nn.Parameter(torch.rand(p, d) * 2 * np.pi)
            if param == "polar": s.r = nn.Parameter(torch.full((p, d), 1 / np.sqrt(d)) * (0.5 + torch.rand(p, d)))
        else: s.dir = c(p, d, sc=1.0); s.r = nn.Parameter(torch.full((p, d), 1 / np.sqrt(d)) * (0.5 + torch.rand(p, d)))
        s.W1 = c(2 * d, h, sc=1 / np.sqrt(2 * d)); s.W2 = c(h, p, sc=1 / np.sqrt(h)); s.d = d
    def emb(s):
        if s.param == "cart": return s.E
        if s.param == "polar": return s.r * torch.exp(1j * s.theta)
        if s.param == "phase": return torch.exp(1j * s.theta) / np.sqrt(s.d)
        return s.r * s.dir / s.dir.abs().clamp(min=1e-6)
    def forward(s, a, b):
        E = s.emb(); x = torch.cat([E[a], E[b]], -1) @ s.W1; return ((x * x) @ s.W2).real

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", default="cart", choices=["cart", "polar", "unit", "phase"]); ap.add_argument("--p", type=int, default=59)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = os.path.join(a.out, f"g6_{a.param}_p{a.p}_s{a.seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    g = torch.Generator().manual_seed(a.seed); A, Bm = torch.meshgrid(torch.arange(a.p), torch.arange(a.p), indexing="ij"); A, Bm = A.ravel(), Bm.ravel()
    Y = (A + Bm) % a.p; idx = torch.randperm(a.p * a.p, generator=g); n = int(0.4 * a.p * a.p); tr, te = idx[:n], idx[n:]
    A, Bm, Y = A.to(dev), Bm.to(dev), Y.to(dev); net = Net(a.param, a.p, seed=a.seed).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98)); hit = None; t0 = time.time(); te_acc = 0.0
    for s in range(a.steps):
        loss = nn.functional.cross_entropy(net(A[tr], Bm[tr]), Y[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if (s + 1) % 100 == 0:
            with torch.no_grad(): te_acc = (net(A[te], Bm[te]).argmax(-1) == Y[te]).float().mean().item()
            if te_acc >= 0.99: hit = s + 1; break
    with torch.no_grad(): mag = net.emb().abs()
    json.dump({"param": a.param, "hit": hit, "final_test_acc": te_acc, "steps_run": s + 1, "sec": round(time.time() - t0, 1),
               "mag_cv": float(mag.std() / mag.mean()), "frac_mag_below_10pct": float((mag < 0.1 * mag.mean()).float().mean())},
              open(os.path.join(od, "final.json"), "w"), indent=1)
    print(a.param, a.seed, hit, te_acc, flush=True)

if __name__ == "__main__":
    main()
