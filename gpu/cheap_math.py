"""G8: cheap-arithmetic weights (no multiplier needed) on the a + b mod p testbed of G7.

Question: can the weights be restricted to values that a chip multiplies for free (a bit shift, a sign flip,
a swap of real and imaginary parts) and still train in as few steps, or fewer?

Every arm keeps a full-precision "shadow" weight that the optimiser updates; the forward pass uses the rounded
weight and the gradient passes straight through the rounding (straight-through estimator, as in DeepShift-Q,
BitNet and iFairy). All three weight tensors (embedding E, W1, W2) are rounded. One float scale per tensor.

Arms (--arm):
  R            real float (control)
  R-pot        real, every weight = sign * s * 2^e, e in [-7, 0]        multiply = shift + sign      (DeepShift / DenseShift)
  R-tern       real, every weight in s * {-1, 0, +1}                    multiply = add / skip        (BitNet b1.58)
  C            complex float (control)
  C-fairy      complex, every weight in s * {+1, -1, +i, -i}            multiply = swap re/im + sign (iFairy)
  C-pot4       complex, s * 2^e * i^k: power-of-two length, one of four directions   = shift + swap + sign
  C-potri      complex, real and imaginary parts each s * (0 or +-2^e) separately    = 4 shifts + 2 adds
  C-conj, C-conj-fairy, C-conj-pot4, C-conj-potri
               the same weights with the conjugate-mirror readout of G7 (logits_c = Re(z . conj E_c))
  C-psk8, C-psk16 (+ C-conj-*): phase rounded to 8 or 16 directions (radio PSK; {+-1,+-i} is QPSK), one length
  C-conj-apsk8/16: 8 or 16 directions times a power-of-two length (APSK)
--pen adds the output-size penalty (pen * mean logit^2).
Note: the hidden layer squares an activation (x * x). That multiply is activation x activation and stays;
only weight multiplies are made cheap here, which is where almost all of a transformer's multiplies are.
Output: results/g8_<arm>_pen<pen>_p<p>_s<seed>/final.json
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn

EMIN = -7  # 8 exponents (2^0 .. 2^-7) + sign = 4 bits per real number

def ste(w, q): return w + (q - w).detach()

def pot(x, s, allow_zero):
    """Round to sign * s * 2^e, e in [EMIN, 0] (rounding is done on log2, i.e. to the nearer power by ratio)."""
    m = (x.abs() / s).clamp_min(1e-30)
    e = torch.round(torch.log2(m)).clamp(EMIN, 0)
    q = torch.sign(x) * s * torch.pow(2.0, e)
    if allow_zero: q = torch.where(m < 2.0 ** (EMIN - 0.5), torch.zeros_like(q), q)
    return q

def quant(w, mode):
    if mode == "float": return w
    if mode == "pot":   s = w.abs().max().detach(); return ste(w, pot(w, s, False))
    if mode == "tern":  s = w.abs().mean().detach(); return ste(w, s * torch.clamp(torch.round(w / s), -1, 1))
    # complex modes: four directions are multiples of i
    k = torch.round(torch.angle(w) / (np.pi / 2)) % 4
    unit = torch.polar(torch.ones_like(k), k * (np.pi / 2))
    unit = torch.complex(torch.round(unit.real), torch.round(unit.imag))          # exact {1, i, -1, -i}
    if mode == "fairy": s = w.abs().mean().detach(); return ste(w, s * unit)
    if mode.startswith("psk") or mode.startswith("apsk"):   # phase on a grid of M directions (radio PSK); apsk: power-of-two length too
        M = int(mode.lstrip("aps").lstrip("k")); ph = torch.round(torch.angle(w) / (2 * np.pi / M)) * (2 * np.pi / M)
        if mode.startswith("apsk"): s = w.abs().max().detach(); return ste(w, torch.polar(pot(w.abs(), s, False), ph))
        s = w.abs().mean().detach(); return ste(w, s * torch.polar(torch.ones_like(ph), ph))
    if mode == "fairy2":   # iFairy's scaling: one scale for weights sent to +-1, another for those sent to +-i
        on_re = (unit.imag == 0)
        a = w.abs()
        s_re = (a * on_re).sum().detach() / on_re.sum().clamp_min(1); s_im = (a * ~on_re).sum().detach() / (~on_re).sum().clamp_min(1)
        return ste(w, torch.complex(unit.real * s_re, unit.imag * s_im))
    if mode == "pot4":  s = w.abs().max().detach(); return ste(w, pot(w.abs(), s, False) * unit)
    if mode == "potri":
        s = torch.maximum(w.real.abs().max(), w.imag.abs().max()).detach()
        return ste(w, torch.complex(pot(w.real, s, True), pot(w.imag, s, True)))
    raise ValueError(mode)

def cplx(*sh, sc): return nn.Parameter(torch.complex(torch.randn(*sh), torch.randn(*sh)) * sc / np.sqrt(2))

class Net(nn.Module):
    def __init__(s, arm, p, seed):
        super().__init__(); torch.manual_seed(seed); s.arm, s.p = arm, p
        s.conj = arm.startswith("C-conj"); s.cx = arm.startswith("C")
        s.mode = arm.split("-")[-1] if arm not in ("R", "C", "C-conj") else "float"
        if s.cx:
            d, h = 45, 90; s.E = cplx(p, d, sc=1 / np.sqrt(d)); s.W1 = cplx(2 * d, h, sc=1 / np.sqrt(2 * d))
            s.W2 = cplx(h, d if s.conj else p, sc=1 / np.sqrt(h))
        else:
            d, h = 64, 128; s.E = nn.Parameter(torch.randn(p, d) / np.sqrt(d))
            s.W1 = nn.Parameter(torch.randn(2 * d, h) / np.sqrt(2 * d)); s.W2 = nn.Parameter(torch.randn(h, p) / np.sqrt(h))
    def forward(s, a, b):
        E, W1, W2 = (quant(t, s.mode) for t in (s.E, s.W1, s.W2))
        x = torch.cat([E[a], E[b]], -1) @ W1; hdn = x * x
        o = hdn @ W2
        if s.conj: return (o @ E.conj().T).real
        return o.real if o.is_complex() else o
    def n_real(s): return sum(q.numel() * (2 if q.is_complex() else 1) for q in s.parameters())

BITS = {"psk8": 3, "psk16": 4, "apsk8": 6, "apsk16": 7, "float": "fp32", "fairy2": 2, "pot": 4, "tern": 1.58, "fairy": 2, "pot4": 5, "potri": 9}   # bits per stored weight (complex: per complex number)

def main():
    arms = ["R", "R-pot", "R-tern", "C", "C-fairy", "C-pot4", "C-potri", "C-conj", "C-conj-fairy", "C-conj-pot4", "C-conj-potri",
            "C-psk8", "C-psk16", "C-conj-psk8", "C-conj-psk16", "C-conj-apsk8", "C-conj-apsk16"]
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default="R-pot", choices=arms)
    ap.add_argument("--p", type=int, default=59); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pen", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = os.path.join(a.out, f"g8_{a.arm}_pen{a.pen}_p{a.p}_s{a.seed}" + (f"_lr{a.lr}" if a.lr != 1e-3 else "")); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    g = torch.Generator().manual_seed(a.seed); A, B = torch.meshgrid(torch.arange(a.p), torch.arange(a.p), indexing="ij"); A, B = A.ravel().to(dev), B.ravel().to(dev)
    Y = (A + B) % a.p; idx = torch.randperm(a.p * a.p, generator=g).to(dev); n = int(0.4 * a.p * a.p); tr, te = idx[:n], idx[n:]
    net = Net(a.arm, a.p, a.seed).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98)); hit = None; t0 = time.time(); acc = 0.0; curve = []
    for s in range(a.steps):
        lo = net(A[tr], B[tr]); loss = nn.functional.cross_entropy(lo, Y[tr]) + a.pen * (lo ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (s + 1) % 100 == 0:
            with torch.no_grad(): acc = (net(A[te], B[te]).argmax(-1) == Y[te]).float().mean().item()
            curve.append([s + 1, round(acc, 4)])
            if acc >= 0.99: hit = s + 1; break
    res = {"arm": a.arm, "mode": net.mode, "pen": a.pen, "lr": a.lr, "seed": a.seed, "hit": hit, "final_test_acc": acc, "steps_run": s + 1,
           "real_params": net.n_real(), "weight_bits": BITS[net.mode], "sec": round(time.time() - t0, 1), "curve": curve}
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

if __name__ == "__main__":
    main()
