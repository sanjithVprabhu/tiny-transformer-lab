"""Numerical cross-check of every derived formula in MATH.md (CPU only, no training).
Run: C:\\ttl\\venv\\Scripts\\python.exe verify_math.py   -> prints each check with predicted vs measured and PASS/FAIL.
"""
import math, sys
import numpy as np, torch
from scipy.stats import norm

torch.manual_seed(0); np.random.seed(0)
RES = []
def check(name, pred, meas, rtol):
    ok = abs(meas - pred) <= rtol * max(abs(pred), 1e-12); RES.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: predicted {pred:.4f}, measured {meas:.4f} (tol {rtol:.0%})", flush=True)

def tern(w, g=64):
    """BitNet-style ternary with one absmean scale per group of g along the last axis (same as quant_low RQ 'tern')."""
    sh = w.shape; X = w.reshape(-1, g); s = X.abs().mean(1, keepdim=True).clamp_min(1e-8)
    return (torch.round(X / s).clamp(-1, 1) * s).reshape(sh)

# ---------- closed-form constants (MATH.md section 2)
a = 1 / math.sqrt(2 * math.pi)                       # threshold tau / sigma
p0 = 2 * norm.cdf(a) - 1                             # zero fraction
rho = (2 / math.pi) * (1 - p0)                       # E[What^2] / sigma^2
beta = math.sqrt(2 / math.pi) * 2 * norm.pdf(a)      # E[W What] / sigma^2
noise = rho - beta ** 2                              # Var(E) / sigma^2
eps2 = noise / beta ** 2                             # relative noise power
c_fp, c_tern = 0.5, rho ** 2 / 2                     # residual branch gain c = rho1 rho2 / 2 (ReLU MLP)
print(f"constants: tau/sigma={a:.4f} p0={p0:.4f} rho={rho:.4f} beta={beta:.4f} noise={noise:.4f} eps2={eps2:.4f} "
      f"c_fp={c_fp} c_tern={c_tern:.4f} flip_k={2 * norm.pdf(a):.4f} dy_ratio={math.sqrt(2 / math.pi) * 2 * norm.pdf(a):.4f}", flush=True)

# ---------- V1: static quantisation statistics
for g in (64, 4096):
    W = torch.randn(4096, 4096, dtype=torch.float64) * 0.37; Wh = tern(W, g); s2 = 0.37 ** 2
    tag = f"g={g}"
    check(f"V1 zero fraction p0 ({tag})", p0, (Wh == 0).double().mean().item(), 0.02)
    check(f"V1 rho = E[What^2]/sigma^2 ({tag})", rho, (Wh ** 2).mean().item() / s2, 0.02)
    check(f"V1 beta = E[W What]/sigma^2 ({tag})", beta, (W * Wh).mean().item() / s2, 0.02)
    E = Wh - beta * W
    check(f"V1 noise Var(E)/sigma^2 ({tag})", noise, (E ** 2).mean().item() / s2, 0.03)
    corr = ((E * W).mean() / (E.std() * W.std())).item(); lim = 0.01 if g > 1000 else 0.03   # g=64: the scale is estimated from 64 weights, an O(1/g) correction
    RES.append(abs(corr) < lim); print(f"[{'PASS' if abs(corr) < lim else 'FAIL'}] V1 quantisation noise orthogonal to W ({tag}): corr {corr:.4f} (need |corr|<{lim}; finite-group bias expected at g=64)")

# ---------- V2: flip rate under sign (Adam-like) updates: q = 2 phi(tau/sigma) * eta / sigma
for n, eta_rel in ((256, 0.01), (1024, 0.01), (1024, 0.003)):
    sig = 1 / math.sqrt(n); eta = eta_rel * sig
    W = torch.randn(n, n, dtype=torch.float64) * sig; T0 = torch.sign(tern(W))
    W2 = W + eta * torch.sign(torch.randn_like(W)); T1 = torch.sign(tern(W2))
    pf = 2 * norm.pdf(a) * eta / sig; tol = max(0.05, 3 / math.sqrt(pf * n * n))   # 3 binomial standard errors
    check(f"V2 flip fraction n={n} eta={eta_rel}sigma", pf, (T0 != T1).double().mean().item(), tol)

# ---------- V3: feature change from one aligned sign step: |dy_tern| / |dy_fp| = sqrt(2/pi) * 2 phi(a) = beta
for n in (256, 1024):
    sig = 1 / math.sqrt(n); eta = 0.01 * sig; m = 512
    W = torch.randn(m, n, dtype=torch.float64) * sig; x = torch.randn(n, dtype=torch.float64); gvec = torch.randn(m, dtype=torch.float64)
    U = torch.sign(torch.outer(gvec, x))                  # descent-aligned sign update (Adam's first step direction)
    dfp = (eta * U) @ x; dt = (tern(W + eta * U) - tern(W)) @ x
    check(f"V3 tern/fp feature change n={n} (dy along update direction)", beta, (dt * torch.sign(gvec)).mean().item() / (dfp * torch.sign(gvec)).mean().item(), 0.06)
    check(f"V3 fp feature change = eta * sum|x| n={n}", eta * x.abs().sum().item(), (dfp * torch.sign(gvec)).mean().item(), 1e-9)

# ---------- V4/V5: deep pre-norm residual ReLU-MLP stacks at init
def stack(d, L, alpha, ternary, B=64, hmult=4):
    W1 = [torch.randn(hmult * d, d, dtype=torch.float64) / math.sqrt(d) for _ in range(L)]
    W2 = [torch.randn(d, hmult * d, dtype=torch.float64) / math.sqrt(hmult * d) for _ in range(L)]
    if ternary: W1 = [tern(w) for w in W1]; W2 = [tern(w) for w in W2]
    W1 = [w.requires_grad_() for w in W1]; W2 = [w.requires_grad_() for w in W2]
    h = torch.randn(B, d, dtype=torch.float64, requires_grad=True); hs = [h]
    for l in range(L):
        hn = h / h.pow(2).mean(-1, keepdim=True).sqrt()
        h = h + alpha * torch.relu(hn @ W1[l].T) @ W2[l].T; h.retain_grad(); hs.append(h)
    for x in hs: x.retain_grad()
    g = torch.randn(B, d, dtype=torch.float64); (h * g).sum().backward()
    var = [x.pow(2).mean().item() for x in hs]; gn = [x.grad.pow(2).sum().item() for x in hs]
    wg = [W2[l].grad.pow(2).sum().item() for l in range(L)]
    return var, gn, wg

for ternary, c in ((False, c_fp), (True, c_tern)):
    nm = "tern" if ternary else "fp"
    for L in (16, 64):
        for alpha, an in ((1.0, "1"), (1 / math.sqrt(L), "1/sqrtL")):
            var, gn, wg = stack(256, L, alpha, ternary)
            check(f"V4 {nm} L={L} alpha={an}: Var(h_L) = 1 + L a^2 c", 1 + L * alpha ** 2 * c, var[-1], 0.10)
            check(f"V5 {nm} L={L} alpha={an}: |d_0|^2/|d_L|^2 = 1 + L a^2 c", 1 + L * alpha ** 2 * c, gn[0] / gn[-1], 0.12)
            # weight-gradient profile: |dL/dW2_l|^2 proportional to |delta_{l+1}|^2 = |d_L|^2 (1+L a^2 c)/(1+(l+1) a^2 c)
            pr = [(1 + L * alpha ** 2 * c) / (1 + (l + 1) * alpha ** 2 * c) for l in range(L)]
            check(f"V5 {nm} L={L} alpha={an}: weight-grad ratio bottom/top", pr[0] / pr[-1], wg[0] / wg[-1], 0.25)

n_ok = sum(RES); print(f"\n{n_ok}/{len(RES)} checks passed", flush=True); sys.exit(0 if n_ok == len(RES) else 1)
