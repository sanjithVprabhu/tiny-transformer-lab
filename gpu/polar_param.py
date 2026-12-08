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
    def __init__(s, param, p, d=45, h=90, seed=0, readout="re"):
        super().__init__(); torch.manual_seed(seed); s.param = param; s.readout = readout
        c = lambda *sh, sc: nn.Parameter(torch.complex(torch.randn(*sh), torch.randn(*sh)) * sc / np.sqrt(2))
        if param == "real":   # control: the CPU study's real x^2 network (width 64, hidden 128), same training
            s.E = nn.Parameter(torch.randn(p, 64) / 8); s.W1 = nn.Parameter(torch.randn(128, 128) / np.sqrt(128)); s.W2 = nn.Parameter(torch.randn(128, p) / np.sqrt(128)); s.d = 64; return
        if param == "cart": s.E = c(p, d, sc=1 / np.sqrt(d))
        elif param in ("polar", "phase"):
            s.theta = nn.Parameter(torch.rand(p, d) * 2 * np.pi)
            if param == "polar": s.r = nn.Parameter(torch.full((p, d), 1 / np.sqrt(d)) * (0.5 + torch.rand(p, d)))
        else: s.dir = c(p, d, sc=1.0); s.r = nn.Parameter(torch.full((p, d), 1 / np.sqrt(d)) * (0.5 + torch.rand(p, d)))
        s.W1 = c(2 * d, h, sc=1 / np.sqrt(2 * d)); s.W2 = c(h, p, sc=1 / np.sqrt(h)); s.d = d
    def emb(s):
        if s.param in ("cart", "real"): return s.E
        if s.param == "polar": return s.r * torch.exp(1j * s.theta)
        if s.param == "phase": return torch.exp(1j * s.theta) / np.sqrt(s.d)
        return s.r * s.dir / s.dir.abs().clamp(min=1e-6)
    def forward(s, a, b, full=False):
        E = s.emb(); x = torch.cat([E[a], E[b]], -1) @ s.W1; o = (x * x) @ s.W2
        if s.param == "real": o = torch.complex(o, torch.zeros_like(o))       # so the same readouts apply
        return o if full else (o.abs() if s.readout == "abs" else o.real)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", default="cart", choices=["cart", "polar", "unit", "phase", "real"]); ap.add_argument("--p", type=int, default=59)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--out", default="results")
    ap.add_argument("--readout", default="re", choices=["re", "abs", "re_pen", "re_magpen"],
                    help="re: logits = real part (imaginary part discarded); abs: logits = magnitude; re_pen: real part, plus a penalty pushing the imaginary part of every logit to zero; re_magpen: control, the same penalty on the whole magnitude |o|^2")
    ap.add_argument("--pen", type=float, default=1.0)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = os.path.join(a.out, f"g6_{a.param}_p{a.p}_s{a.seed}" + ("" if a.readout == "re" else f"_{a.readout}") + ("" if a.pen == 1.0 else f"_pen{a.pen}")); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    g = torch.Generator().manual_seed(a.seed); A, Bm = torch.meshgrid(torch.arange(a.p), torch.arange(a.p), indexing="ij"); A, Bm = A.ravel(), Bm.ravel()
    Y = (A + Bm) % a.p; idx = torch.randperm(a.p * a.p, generator=g); n = int(0.4 * a.p * a.p); tr, te = idx[:n], idx[n:]
    A, Bm, Y = A.to(dev), Bm.to(dev), Y.to(dev); net = Net(a.param, a.p, seed=a.seed, readout="abs" if a.readout == "abs" else "re").to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98)); hit = None; t0 = time.time(); te_acc = 0.0
    for s in range(a.steps):
        o = net(A[tr], Bm[tr], full=True); logits = o.abs() if a.readout == "abs" else o.real
        loss = nn.functional.cross_entropy(logits, Y[tr]) + (a.pen * (o.imag ** 2).mean() if a.readout == "re_pen" else a.pen * (o.abs() ** 2).mean() if a.readout == "re_magpen" else 0)
        opt.zero_grad(); loss.backward(); opt.step()
        if (s + 1) % 100 == 0:
            with torch.no_grad(): te_acc = (net(A[te], Bm[te]).argmax(-1) == Y[te]).float().mean().item()
            if te_acc >= 0.99: hit = s + 1; break
    with torch.no_grad(): mag = net.emb().abs()
    with torch.no_grad(): o = net(A[te], Bm[te], full=True); imag_share = float((o.imag ** 2).mean() / ((o.abs() ** 2).mean() + 1e-12))
    json.dump({"param": a.param, "readout": a.readout, "imag_share_of_output_power": imag_share, "hit": hit, "final_test_acc": te_acc, "steps_run": s + 1, "sec": round(time.time() - t0, 1),
               "mag_cv": float(mag.std() / mag.mean()), "frac_mag_below_10pct": float((mag < 0.1 * mag.mean()).float().mean())},
              open(os.path.join(od, "final.json"), "w"), indent=1)
    print(a.param, a.seed, hit, te_acc, flush=True)

if __name__ == "__main__":
    main()
