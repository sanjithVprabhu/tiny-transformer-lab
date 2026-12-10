"""G17: do wave (helix) number embeddings give a language model the head start that pre-trained embeddings give?

Setting of Zhou et al. 2024 (NeurIPS, "Pre-trained LLMs use Fourier features to compute addition"): each number 0..520
is ONE token (as in GPT-2's tokenizer), problems a + b = c with a, b in 0..260. Models trained from scratch learn it
badly; copying GPT-2's pre-trained number embeddings into a fresh model rescues it. Published LLMs store numbers on a
helix: a line plus circles of period 2, 5, 10, 100 (Kantamneni & Tegmark 2025). Arms (number-token embeddings only;
'+', '=' and everything else are ordinary):
  free         random embeddings (control: from scratch)
  pretrained   GPT-2's own embeddings for the number tokens (needs the gpt2 download; if d != 768, their top-d principal
               components) - the published rescue, as a positive control
  helix-init   start on a helix: [n/N, cos(2 pi n/T), sin(2 pi n/T) for T in 2, 5, 10, 100] times a random map; free afterwards
  helix-lock   stay on that helix: embedding = helix(n) @ W, only W is learned (the boundary condition imposed for good)
  collapse     free until --collapse_at, then kept to its K strongest waves along n (cosine basis: a line with free ends)
  tuner        free table PLUS a "frequency tuner": [n/N, cos(w_j n), sin(w_j n)] W with J learnable dials w_j, started at
               random periods (log-uniform 2..N). Tests whether the model tunes itself to the helix periods 2, 5, 10, 100.
  adaptive     free, but waves (cosine basis along n) that stay weak and stop growing are dropped one by one during
               training (adaptive_band.py): the model picks its own band; still-growing waves are never dropped
  sphere       every embedding row normalised to length 1 times a learned scale (nGPT-style)
Model: a small causal transformer (input and output embeddings tied, as in GPT-2). Metric: steps to 95% / 99% exact
answers on held-out pairs. Saves model.pt + config.json for infer_bench.py, and the number embeddings for geometry.
Output: results/g17_<arm>_d<d>_L<layers>_s<seed>/
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N, AMAX = 521, 260; PLUS, EQ = N, N + 1; V = N + 2; PERIODS = (2, 5, 10, 100)

def helix(n):
    n = torch.as_tensor(n, dtype=torch.float64); cols = [n / N]
    for T in PERIODS: cols += [torch.cos(2 * math.pi * n / T), torch.sin(2 * math.pi * n / T)]
    return torch.stack(cols, -1).float()

class Tiny(nn.Module):
    def __init__(s, arm, d, L, H, seed, K=10, pre=None, basis="dct", J=8, tinit="random"):
        super().__init__(); torch.manual_seed(seed); s.arm, s.d, s.K = arm, d, K; s.collapsed = False
        s.E = nn.Parameter(torch.randn(V, d) * 0.02); s.pos = nn.Parameter(torch.randn(8, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        s.blocks = nn.TransformerEncoder(layer, L, enable_nested_tensor=False); s.ln = nn.LayerNorm(d)
        s.register_buffer("Hx", helix(torch.arange(N)))
        if arm == "helix-init":
            with torch.no_grad(): R = torch.randn(s.Hx.shape[1], d); s.E[:N] = s.Hx @ R; s.E[:N] *= 0.02 * math.sqrt(d) / s.E[:N].norm(dim=1).mean()
        if arm == "helix-lock": s.W = nn.Parameter(torch.randn(s.Hx.shape[1], d) * 0.02 * math.sqrt(d / s.Hx.shape[1]))
        if arm == "pretrained" and pre is not None:
            with torch.no_grad(): P = pre - pre.mean(0); s.E[:N] = (P @ torch.linalg.svd(P, full_matrices=False)[2][:d].T) if pre.shape[1] != d else pre; s.E[:N] *= 0.02 * math.sqrt(d) / s.E[:N].norm(dim=1).mean()
        if arm == "sphere": s.scale = nn.Parameter(torch.tensor(1.0))
        if arm == "tuner":
            g = torch.Generator().manual_seed(seed + 7); T0 = torch.exp(torch.rand(J, generator=g) * math.log(N / 2)) * 2   # periods log-uniform in [2, N]
            if tinit == "helix": T0[: len(PERIODS)] = torch.tensor(PERIODS[:J], dtype=torch.float32)          # the LLM helix periods 2, 5, 10, 100 as the first dials
            s.w = nn.Parameter(2 * math.pi / T0); s.Wt = nn.Parameter(torch.randn(2 * J + 1, d, generator=g) * 0.02); s.T0 = T0.tolist()
        if arm in ("collapse", "adaptive"):
            n = torch.arange(N, dtype=torch.float64); k = torch.arange(N, dtype=torch.float64)
            Bm = torch.cos(math.pi * (n[:, None] + 0.5) * k[None] / N); fq = k.long()   # orthonormal cosine basis (DCT-II): a line with free ends
            if basis == "fourier":   # ring waves: constant, then a cos/sin pair for each whole number of turns (period N/k)
                kk = torch.arange(1, (N - 1) // 2 + 1, dtype=torch.float64); ang = 2 * math.pi * n[:, None] * kk[None] / N
                Bm = torch.cat([torch.ones(N, 1, dtype=torch.float64), torch.stack([ang.cos(), ang.sin()], -1).reshape(N, -1)], 1)
                fq = torch.cat([torch.zeros(1), kk.repeat_interleave(2)]).long()
            Bm = Bm / Bm.norm(dim=0, keepdim=True)
            s.register_buffer("B", Bm.float()); s.register_buffer("fq", fq); s.c = nn.Parameter(torch.zeros(N, d)); s.register_buffer("mask", torch.zeros(N, 1))
        s.register_buffer("causal", torch.triu(torch.full((8, 8), float("-inf")), 1))
    def emb(s):
        E = s.E
        if s.arm == "helix-lock": E = torch.cat([s.Hx @ s.W, E[N:]])
        if s.arm == "collapse" and s.collapsed: E = torch.cat([s.B @ (s.c * s.mask), E[N:]])
        if s.arm == "tuner":
            n = torch.arange(N, device=s.w.device, dtype=torch.float32)[:, None]; ang = n * s.w[None]
            E = torch.cat([E[:N] + torch.cat([n / N, ang.cos(), ang.sin()], 1) @ s.Wt, E[N:]])
        if s.arm == "sphere": E = s.scale * E / E.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return E
    @torch.no_grad()
    def collapse(s):
        c = s.B.T @ s.E[:N]; keep = (c ** 2).sum(1).argsort(descending=True)[:s.K]; s.mask.zero_(); s.mask[keep] = 1; s.c.copy_(c); s.collapsed = True
        return keep.tolist()
    def forward(s, x):
        E = s.emb(); h = E[x] + s.pos[: x.shape[1]]; h = s.blocks(h, mask=s.causal[: x.shape[1], : x.shape[1]], is_causal=True)
        return s.ln(h) @ E.T

def data(seed):
    a, b = np.meshgrid(np.arange(AMAX + 1), np.arange(AMAX + 1), indexing="ij"); a, b = a.ravel(), b.ravel()
    X = np.stack([a, np.full_like(a, PLUS), b, np.full_like(a, EQ)], 1); y = a + b
    idx = np.random.default_rng(seed).permutation(len(a)); n = int(0.8 * len(a))
    return torch.tensor(X[idx[:n]]), torch.tensor(y[idx[:n]]), torch.tensor(X[idx[n:]]), torch.tensor(y[idx[n:]])

def pretrained_rows():
    from transformers import GPT2TokenizerFast, GPT2Model
    tok = GPT2TokenizerFast.from_pretrained("gpt2"); wte = GPT2Model.from_pretrained("gpt2").wte.weight.detach()
    ids = [tok.encode(str(n)) for n in range(N)]; assert all(len(i) == 1 for i in ids), "a number is not one GPT-2 token"
    return wte[[i[0] for i in ids]].float()

def build(cfg, pre=None): return Tiny(cfg["arm"], cfg["d"], cfg["layers"], cfg["heads"], cfg["seed"], cfg["K"], pre, cfg.get("basis", "dct"), cfg.get("J", 8), cfg.get("tinit", "random"))

@torch.no_grad()
def accuracy(model, X, y, dev, bs=4096):
    ok = 0
    for i in range(0, len(X), bs):
        lo = model(X[i:i + bs].to(dev))[:, -1, :N]; ok += (lo.argmax(-1).cpu() == y[i:i + bs]).sum().item()
    return ok / len(X)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default="helix-lock", choices=["free", "pretrained", "helix-init", "helix-lock", "collapse", "adaptive", "sphere", "tuner"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--collapse_at", type=int, default=500); ap.add_argument("--K", type=int, default=10); ap.add_argument("--cover", type=float, default=0.9); ap.add_argument("--patience", type=int, default=3); ap.add_argument("--warmup", type=int, default=200); ap.add_argument("--check", type=int, default=100); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--tinit", default="random", choices=["random", "helix"], help="tuner: dials start at random periods, or the first ones at 2, 5, 10, 100")
    ap.add_argument("--J", type=int, default=8); ap.add_argument("--w_lr", type=float, default=1e-2, help="tuner: learning rate of the frequency dials")
    ap.add_argument("--basis", default="dct", choices=["dct", "fourier", "eigen"], help="adaptive: waves on a line (dct), on a ring (fourier), or the table's own eigenvectors (eigen)")
    ap.add_argument("--score", default="amp", choices=["amp", "grad", "both"], help="adaptive: keep waves by occupation (amp), by gradient drive (grad, golden-rule), or either"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = f"g17_{a.arm}" + (str(a.collapse_at) if a.arm == "collapse" else f"-c{a.cover}p{a.patience}" + ("" if a.basis == "dct" else "-" + a.basis) + ("" if a.score == "amp" else "-" + a.score) if a.arm == "adaptive" else f"J{a.J}" + ("-frozen" if a.w_lr == 0 else "" if a.w_lr == 1e-2 else f"-wlr{a.w_lr}") + ("-helix" if a.tinit == "helix" else "") if a.arm == "tuner" else "") + f"_d{a.d}_L{a.layers}_s{a.seed}"; od = os.path.join(a.out, name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    cfg = {"kind": "llm_numbers", "arm": a.arm, "cover": a.cover, "patience": a.patience, "d": a.d, "layers": a.layers, "heads": a.heads, "seed": a.seed, "K": a.K, "basis": a.basis, "score": a.score, "J": a.J, "tinit": a.tinit, "w_lr": a.w_lr}
    model = build(cfg, pretrained_rows() if a.arm == "pretrained" else None).to(dev); Xtr, ytr, Xte, yte = data(a.seed); g = torch.Generator().manual_seed(a.seed)
    groups = [{"params": [q for nm, q in model.named_parameters() if nm != "w"]}] + ([{"params": [model.w], "lr": a.w_lr, "weight_decay": 0.0, "dial": True}] if a.arm == "tuner" and a.w_lr > 0 else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd); hit95 = hit99 = kept = None; curve = []; dial_traj = []; t0 = time.time()
    if a.arm == "tuner" and a.w_lr == 0: model.w.requires_grad_(False)     # frozen dials = fixed random Fourier features (control)
    if a.arm == "adaptive":
        from adaptive_band import AdaptiveBand, EigenBand
        band = EigenBand(N, a.d, warmup=a.warmup, check=a.check, cover=a.cover, patience=a.patience) if a.basis == "eigen" else \
               AdaptiveBand(model.B, model.fq, warmup=a.warmup, check=a.check, cover=a.cover, patience=a.patience, score=a.score)
    for s in range(a.steps):
        if a.arm == "collapse" and s == a.collapse_at: kept = model.collapse()
        i = torch.randint(0, len(Xtr), (a.batch,), generator=g); x, y = Xtr[i].to(dev), ytr[i].to(dev)
        for gr in opt.param_groups: gr["lr"] = (a.w_lr if gr.get("dial") else a.lr) * min(1, (s + 1) / 200)
        loss = F.cross_entropy(model(x)[:, -1], y); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if a.arm == "adaptive" and a.basis != "eigen": band.observe(model.E.grad[:N])
        opt.step()
        if a.arm == "adaptive": band.step(model.E.data[:N], s + 1); band.project(model.E.data[:N])
        if (s + 1) % a.eval_every == 0:
            model.eval(); acc = accuracy(model, Xte, yte, dev); model.train(); curve.append([s + 1, round(acc, 4)])
            if a.arm == "tuner": dial_traj.append([s + 1, [round(float(2 * math.pi / w), 3) for w in model.w.detach().abs().clamp_min(1e-6).cpu()]])   # do the dials lock before or after the click?
            hit95 = hit95 or (s + 1 if acc >= 0.95 else None); hit99 = hit99 or (s + 1 if acc >= 0.99 else None)
            if hit99 and s + 1 >= hit99 + 1000: break
    if not curve: model.eval(); curve.append([s + 1, round(accuracy(model, Xte, yte, dev), 4)]); model.train()   # run shorter than one eval interval
    torch.save(model.state_dict(), os.path.join(od, "model.pt")); json.dump(cfg, open(os.path.join(od, "config.json"), "w"))
    with torch.no_grad(): np.save(os.path.join(od, "num_emb.npy"), model.emb()[:N].cpu().numpy())
    res = {**cfg, "hit95": hit95, "hit99": hit99, "final_test_acc": curve[-1][1], "steps_run": s + 1, "kept_waves": band.kept() if a.arm == "adaptive" else kept, "band_log": band.log if a.arm == "adaptive" else None, "sec": round(time.time() - t0, 1), "curve": curve,
           **({"tuner_T0": [round(t, 2) for t in model.T0], "tuner_T": [round(float(2 * math.pi / w.abs().clamp_min(1e-6)), 2) for w in model.w.detach().cpu()], "dial_traj": dial_traj} if a.arm == "tuner" else {})}
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

if __name__ == "__main__":
    main()
