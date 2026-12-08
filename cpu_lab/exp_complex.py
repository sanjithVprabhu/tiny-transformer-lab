"""Real vs complex-valued networks on modular addition (a + b mod 59), the standard task where networks are known to learn
'clock' (rotation) structure. Same architecture: embed a and b, concatenate, linear -> activation -> linear -> logits.
  real    : d=64, hidden 128 (all real numbers)
  complex : d=45, hidden 90, every weight a complex number (about the same number of real parameters); logits = real part
Activations: 'gelu' (complex: applied to real and imaginary parts separately), 'square' (x^2 / z^2: z^2 doubles the angle).
Full-batch AdamW, weight decay 1.0, 40% of the 3481 pairs used for training, the rest for testing. Up to 20k steps.
Measured: steps until test accuracy >= 99%, and the structure of the learned number embeddings:
  phase lock R: for each embedding coordinate, how well its angle (complex) / its Fourier phase (real) follows 2*pi*k*a/59
  for a single frequency k (1 = perfect clock, ~0.3 = random)."""
import json, sys, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(1); p = 59

def data(seed):
    g = torch.Generator().manual_seed(seed); a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.ravel(), b.ravel(); y = (a + b) % p; idx = torch.randperm(p * p, generator=g); n = int(0.4 * p * p)
    return (a[idx[:n]], b[idx[:n]], y[idx[:n]]), (a[idx[n:]], b[idx[n:]], y[idx[n:]])

class Net(torch.nn.Module):
    def __init__(s, cplx, act, seed, dims=None):
        super().__init__(); torch.manual_seed(seed); s.c, s.act = cplx, act
        d, h = dims or ((45, 90) if cplx else (64, 128)); dt = torch.cfloat if cplx else torch.float
        s.E = torch.nn.Parameter(torch.randn(p, d, dtype=dt) / d ** 0.5)
        s.W1 = torch.nn.Parameter(torch.randn(2 * d, h, dtype=dt) / (2 * d) ** 0.5)
        s.W2 = torch.nn.Parameter(torch.randn(h, p, dtype=dt) / h ** 0.5)
    def forward(s, a, b):
        x = torch.cat([s.E[a], s.E[b]], -1) @ s.W1
        if s.act == "square": x = x * x
        elif s.act == "pairsq":            # real weights, but each pair (u, v) of hidden units -> (u^2 - v^2, 2uv): the complex square, done in real numbers
            u, v = x[..., 0::2], x[..., 1::2]; x = torch.stack([u * u - v * v, 2 * u * v], -1).flatten(-2)
        else: x = torch.complex(F.gelu(x.real), F.gelu(x.imag)) if s.c else F.gelu(x)
        o = x @ s.W2; return o.real if s.c else o
    def nparams(s): return sum(t.numel() * (2 if t.is_complex() else 1) for t in s.parameters())

def phase_lock(E):
    """per coordinate: best single-frequency phase lock over k = 1..29. Complex: the coordinate's own angle.
    Real: the coordinate's values over a, Fourier-analysed (fraction of its power in its best frequency, and that frequency)."""
    a = np.arange(p); out = []
    for j in range(E.shape[1]):
        col = E[:, j]
        if np.iscomplexobj(col):
            z = col / (np.abs(col) + 1e-12); Rs = [abs(np.mean(z * np.exp(-2j * np.pi * k * a / p))) for k in range(1, p)]
            k = int(np.argmax(Rs)) + 1; out.append((float(max(Rs)), min(k, p - k), float(np.std(np.abs(col)) / (np.mean(np.abs(col)) + 1e-12))))
        else:
            f = np.abs(np.fft.fft(col - col.mean())) ** 2; f = f[1:p // 2 + 1]; k = int(np.argmax(f)) + 1
            out.append((float(f.max() / f.sum()), k, None))
    return out

def run(cplx, act, seed, steps=20000, dims=None):
    (ta, tb, ty), (va, vb, vy) = data(seed); net = Net(cplx, act, seed, dims)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98)); hit_train = hit = None; log = []
    pl0 = phase_lock(net.E.detach().numpy())
    for s in range(steps):
        loss = F.cross_entropy(net(ta, tb), ty); opt.zero_grad(); loss.backward(); opt.step()
        if (s + 1) % 100 == 0:
            with torch.no_grad():
                tr = (net(ta, tb).argmax(-1) == ty).float().mean().item(); te = (net(va, vb).argmax(-1) == vy).float().mean().item()
            log.append((s + 1, round(loss.item(), 4), tr, te))
            if hit_train is None and tr >= 0.99: hit_train = s + 1
            if te >= 0.99: hit = s + 1; break
    E = net.E.detach().numpy(); pl = phase_lock(E)
    res = {"model": ("complex" if cplx else "real") + "-" + act + (f"-{dims[0]}x{dims[1]}" if dims else ""), "seed": seed, "params": net.nparams(), "train99": hit_train, "test99": hit,
           "final_test": log[-1][3], "lock_median": float(np.median([x[0] for x in pl])), "lock_median_at_init": float(np.median([x[0] for x in pl0])),
           "lock_frac_over_0.9": float(np.mean([x[0] > 0.9 for x in pl])), "freqs": sorted(set(x[1] for x in pl if x[0] > 0.9)),
           "log": log[::10]}
    if cplx:
        res["magnitude_spread_median"] = float(np.median([x[2] for x in pl]))
        Ws = [net.W1.detach().numpy(), net.W2.detach().numpy()]
        res["imag_energy_frac"] = float(sum((np.imag(w) ** 2).sum() for w in Ws + [E]) / sum((np.abs(w) ** 2).sum() for w in Ws + [E]))
    np.save(f"cplx/E_{res['model']}_{seed}.npy", E); return res

if __name__ == "__main__":
    import os; os.makedirs("cplx", exist_ok=True); from multiprocessing import Pool
    jobs = [(c, a, s) for c in (False, True) for a in ("gelu", "square") for s in (0, 1, 2)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 1) as pool: res = pool.starmap(run, jobs)
    for r in res: print({k: v for k, v in r.items() if k != "log"}, flush=True)
    json.dump(res, open("exp_complex.json", "w"), indent=1)
