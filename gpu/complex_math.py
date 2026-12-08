"""G7: mathematical conditions that complex numbers supply, tested as training-speed levers (a + b mod p).

Base network: embed a and b, concatenate, linear, square, readout (the CPU study's z^2 / x^2 networks).
Arms (--arm):
  C        complex, Cartesian weights, untied readout W2 (baseline; logits = Re)
  C-conj   H-alpha  conjugate tying: readout rotates back with the conjugate of the input embedding,
                    logits_c = Re(z . conj(E_c)), z = hidden @ W2a   (the output side is the mirror of the input side)
  C-same   control  the same tying without the conjugate: logits_c = Re(z . E_c)
  R        real x^2 network, untied (control)
  R-tied   real network with ordinary weight tying, logits_c = z . E_c (control for C-conj)
  R-four   H-beta   real network whose embedding is stored as half of its Fourier spectrum over a
                    (E[a] = Re sum_k c_k e^{2 pi i k a / p}, k = 0..(p-1)/2; the other half is the conjugate mirror).
                    Exact reparametrisation: same functions, different training dynamics
  R-four-L1         the same, plus group sparsity on frequencies (sum_k ||c_k||), since clock addition needs few of them
  C-phaseW H-eps    complex, first-layer weights constrained to |w| = const (only angles learned: half the numbers)
--pen adds the output-size penalty (pen * mean |logit|^2), the strongest baseline found so far.
Output: results/g7_<arm>_pen<pen>_p<p>_s<seed>/final.json with steps to 99% test accuracy and parameter counts.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn

def cplx(*sh, sc): return nn.Parameter(torch.complex(torch.randn(*sh), torch.randn(*sh)) * sc / np.sqrt(2))

class Net(nn.Module):
    def __init__(s, arm, p, seed):
        super().__init__(); torch.manual_seed(seed); s.arm, s.p = arm, p
        if arm.startswith("C"):
            d, h = 45, 90; s.E = cplx(p, d, sc=1 / np.sqrt(d))
            if arm == "C-phaseW": s.th1 = nn.Parameter(torch.rand(2 * d, h) * 2 * np.pi); s.s1 = 1 / np.sqrt(2 * d)
            else: s.W1 = cplx(2 * d, h, sc=1 / np.sqrt(2 * d))
            s.W2 = cplx(h, d, sc=1 / np.sqrt(h)) if arm in ("C-conj", "C-same") else cplx(h, p, sc=1 / np.sqrt(h))
        else:
            d, h = 64, 128
            if arm.startswith("R-four"):
                K = (p + 1) // 2; s.c = nn.Parameter(torch.complex(torch.randn(K, d), torch.randn(K, d)) / np.sqrt(2 * d * K) * np.sqrt(p))
                k = torch.arange(K)[None, :]; a = torch.arange(p)[:, None]; s.register_buffer("F", torch.exp(2j * np.pi * k * a / p))  # (p, K)
            else: s.E = nn.Parameter(torch.randn(p, d) / np.sqrt(d))
            s.W1 = nn.Parameter(torch.randn(2 * d, h) / np.sqrt(2 * d))
            s.W2 = nn.Parameter(torch.randn(h, d if arm == "R-tied" else p) / np.sqrt(h))
    def emb(s):
        if s.arm.startswith("R-four"):
            w = torch.ones(s.c.shape[0], device=s.c.device); w[1:] = 2.0            # each k > 0 stands for itself and its conjugate mirror
            return ((s.F * w[None]) @ s.c).real / np.sqrt(s.p)
        return s.E
    def forward(s, a, b):
        E = s.emb(); W1 = s.s1 * torch.exp(1j * s.th1) if s.arm == "C-phaseW" else s.W1
        x = torch.cat([E[a], E[b]], -1) @ W1; hdn = x * x
        if s.arm == "C-conj": return ((hdn @ s.W2) @ E.conj().T).real
        if s.arm == "C-same": return ((hdn @ s.W2) @ E.T).real
        if s.arm == "R-tied": return (hdn @ s.W2) @ E.T
        o = hdn @ s.W2; return o.real if o.is_complex() else o
    def n_real(s): return sum(q.numel() * (2 if q.is_complex() else 1) for q in s.parameters())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="C", choices=["C", "C-conj", "C-same", "R", "R-tied", "R-four", "R-four-L1", "C-phaseW"])
    ap.add_argument("--p", type=int, default=59); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pen", type=float, default=0.0)
    ap.add_argument("--l1", type=float, default=1e-3); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = os.path.join(a.out, f"g7_{a.arm}_pen{a.pen}_p{a.p}_s{a.seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    g = torch.Generator().manual_seed(a.seed); A, B = torch.meshgrid(torch.arange(a.p), torch.arange(a.p), indexing="ij"); A, B = A.ravel().to(dev), B.ravel().to(dev)
    Y = (A + B) % a.p; idx = torch.randperm(a.p * a.p, generator=g).to(dev); n = int(0.4 * a.p * a.p); tr, te = idx[:n], idx[n:]
    net = Net(a.arm, a.p, a.seed).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98)); hit = None; t0 = time.time(); acc = 0.0
    for s in range(a.steps):
        lo = net(A[tr], B[tr]); loss = nn.functional.cross_entropy(lo, Y[tr]) + a.pen * (lo ** 2).mean()
        if a.arm == "R-four-L1": loss = loss + a.l1 * net.c.abs().pow(2).sum(1).sqrt().sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if (s + 1) % 100 == 0:
            with torch.no_grad(): acc = (net(A[te], B[te]).argmax(-1) == Y[te]).float().mean().item()
            if acc >= 0.99: hit = s + 1; break
    res = {"arm": a.arm, "pen": a.pen, "seed": a.seed, "hit": hit, "final_test_acc": acc, "steps_run": s + 1, "real_params": net.n_real(), "sec": round(time.time() - t0, 1)}
    if a.arm.startswith("R-four"):
        with torch.no_grad(): pw = net.c.abs().pow(2).sum(1); res["top5_freq_share"] = float(pw[1:].sort(descending=True).values[:5].sum() / pw[1:].sum())
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print(res, flush=True)

if __name__ == "__main__":
    main()
