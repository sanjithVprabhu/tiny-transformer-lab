"""G5: a transformer that is complex-valued from the embedding to the last layer, with real logits, against a real
transformer with the same number of real parameters.

Hypothesis (from the CPU study and prior work): a fully complex model learns clearly faster on cyclic / positional
structure (modular arithmetic, weekdays, clock time) and breaks even on non-cyclic tasks (plain addition).

Complex architecture (--arch cplx-*), every weight and activation complex (torch.cfloat), width chosen so the count of
REAL numbers matches the real baseline within a few percent:
  positions  rope  : token embedding E[j] in C^d; queries and keys rotated by e^{i * pos * freq_k} (RoPE done natively)
             phase : Wang et al. (ICLR 2020) word functions, emb(j, pos)_k = r_jk * e^{i (w_jk * pos + t_jk)}:
                     magnitude = meaning, phase = position; no other position signal
  norm       complex RMSNorm: z / sqrt(mean |z|^2), real gain
  attention  scores = Re(q . conj(k)) / sqrt(d_head), causal softmax (real), output = weights x complex values
  ffn        cmul  : g * u, two complex projections multiplied as complex numbers (rotations compose), then down
             split : GELU on real and imaginary parts separately (control: never mixes them)
  head       logits = Re(W_out h)  (real, as the loss needs)
Real baselines (--arch real-*): the standard pre-norm GPT of complex_cyclic.py (learned absolute positions), GELU or SwiGLU.
Tasks: those of complex_cyclic.py (modadd, clock, weekday, plain). Metric: steps until test accuracy >= --target.
Output: results/g5_<task>_<arch>_s<seed>/{config,metrics.jsonl,final}.json
"""
import argparse, json, os, time, math, contextlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import skills as S
from complex_cyclic import make_task, Net as RealNet
import torch.nn.utils.parametrize as P
from cheap_math import quant

class Round(nn.Module):   # forward pass sees the rounded weight; the gradient passes straight through to the shadow weight
    def __init__(s, mode): super().__init__(); s.mode = mode
    def forward(s, w): return quant(w, s.mode)

def round_weights(model, mode, scope="all"):
    """Round every weight matrix and embedding table (not norm gains) to the cheap set `mode` (see cheap_math.py).
    scope 'blocks': only the transformer blocks' projections; embeddings and output head stay full precision (as BitNet / iFairy)."""
    n = 0
    mods = [m for b in model.blocks for m in b.modules()] if scope == "blocks" else list(model.modules())
    for mod in mods:
        for pn in ("w", "weight", "E", "c"):
            p = getattr(mod, pn, None)
            if isinstance(p, nn.Parameter) and p.dim() == 2 and not isinstance(mod, (nn.LayerNorm, CNorm)):
                P.register_parametrization(mod, pn, Round(mode)); n += p.numel()
    return n

def cparam(*shape, scale):
    return nn.Parameter(torch.complex(torch.randn(*shape), torch.randn(*shape)) * (scale / math.sqrt(2)))

class CLinear(nn.Module):
    def __init__(s, din, dout): super().__init__(); s.w = cparam(dout, din, scale=1 / math.sqrt(din))
    def forward(s, x): return x @ s.w.T

class CNorm(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, z): return z / torch.sqrt((z.real ** 2 + z.imag ** 2).mean(-1, keepdim=True) + 1e-6) * s.g

class CBlock(nn.Module):
    def __init__(s, d, heads, ffn, rope):
        super().__init__(); s.h, s.ffn, s.rope = heads, ffn, rope
        s.n1, s.n2 = CNorm(d), CNorm(d); s.qkv = CLinear(d, 3 * d); s.o = CLinear(d, d)
        hid = int(8 * d / 3) if ffn == "cmul" else 4 * d
        if ffn == "cmul": s.g, s.u, s.down = CLinear(d, hid), CLinear(d, hid), CLinear(hid, d)
        else: s.up, s.down = CLinear(d, hid), CLinear(hid, d)
    def forward(s, x, rot):
        B, T, D = x.shape; dh = D // s.h
        q, k, v = (t.reshape(B, T, s.h, dh).transpose(1, 2) for t in s.qkv(s.n1(x)).split(D, -1))
        if s.rope: q, k = q * rot[:T], k * rot[:T]
        sc = (q @ k.conj().transpose(-1, -2)).real / math.sqrt(dh)
        sc = sc.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1), float("-inf"))
        y = (sc.softmax(-1).to(v.dtype) @ v).transpose(1, 2).reshape(B, T, D); x = x + s.o(y)
        z = s.n2(x)
        if s.ffn == "cmul": h = s.g(z) * s.u(z)
        else: h = s.up(z); h = torch.complex(F.gelu(h.real), F.gelu(h.imag))
        return x + s.down(h)

class CNet(nn.Module):
    def __init__(s, pos, ffn, d=180, layers=4, heads=4, ctx=32, readout="head", digit_fourier=False):
        super().__init__(); s.pos = pos; dh = d // heads; s.readout = readout; s.digit_fourier = digit_fourier
        if pos == "phase":
            s.r = nn.Parameter(torch.randn(256, d) * 0.02 * math.sqrt(2)); s.w = nn.Parameter(torch.randn(256, d) * 0.5); s.t = nn.Parameter(torch.rand(256, d) * 2 * math.pi)
        else: s.E = cparam(256, d, scale=0.02 * math.sqrt(2))
        if digit_fourier:   # digits 0-9 (bytes 48-57) stored as 10 frequency components around a 10-step clock
            s.c = cparam(10, d, scale=0.02 * math.sqrt(2)); v = torch.arange(10)
            s.register_buffer("F10", torch.exp(2j * math.pi * v[:, None] * v[None, :] / 10) / math.sqrt(10), persistent=False)
        if readout == "conj": s.tau = nn.Parameter(torch.tensor(10.0))   # logit scale for the tied readout
        freqs = 1.0 / (10000 ** (torch.arange(dh) / dh)); ang = torch.arange(ctx)[:, None] * freqs[None]
        s.register_buffer("rot", torch.polar(torch.ones_like(ang), ang), persistent=False)   # (ctx, dh): e^{i pos freq}
        s.blocks = nn.ModuleList([CBlock(d, heads, ffn, rope=(pos == "rope")) for _ in range(layers)]); s.n = CNorm(d); s.head = CLinear(d, 256)
    def forward(s, idx, full=False):
        T = idx.shape[1]
        if s.pos == "phase":
            p = torch.arange(T, device=idx.device, dtype=torch.float32)[None, :, None]
            x = s.r[idx] * torch.exp(1j * (s.w[idx] * p + s.t[idx]))
        else: x = s.table()[idx]
        for b in s.blocks: x = b(x, s.rot)
        if s.readout == "conj":   # the output side is the conjugate mirror of the input embedding: rotate back, read the real part
            o = s.tau * (s.n(x) @ s.table().conj().T) / math.sqrt(s.n.g.numel())
        else: o = s.head(s.n(x))
        return o if full else o.real
    def table(s):
        if not s.digit_fourier: return s.E
        return torch.cat([s.E[:48], s.F10 @ s.c, s.E[58:]], 0)

def n_real(m): return sum(p.numel() * (2 if p.is_complex() else 1) for p in m.parameters())

def build(arch, d_real, layers, heads, readout="head", digit_fourier=False, ctx=32):
    if arch.startswith("real-"): return RealNet(arch[5:], d_real, layers, heads, ctx=ctx)
    _, pos, ffn = arch.split("-"); target = n_real(RealNet("swiglu", d_real, layers, heads, ctx=ctx))
    best = None
    for d in range(heads * 2, 2 * d_real, heads * 2):       # widest complex width whose real-number count is closest to the target
        n = n_real(CNet(pos, ffn, d, layers, heads, ctx=ctx, readout=readout, digit_fourier=digit_fourier)); best = (abs(n - target), d) if best is None or abs(n - target) < best[0] else best
        if n > target: break
    return CNet(pos, ffn, best[1], layers, heads, ctx=ctx, readout=readout, digit_fourier=digit_fourier)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="modadd", choices=["modadd", "clock", "weekday", "plain"])
    ap.add_argument("--arch", default="cplx-rope-cmul", choices=["real-gelu", "real-swiglu", "cplx-rope-cmul", "cplx-phase-cmul", "cplx-rope-split"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--d", type=int, default=256, help="real baseline width; complex width is matched by parameter count")
    ap.add_argument("--layers", type=int, default=4); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--eval_every", type=int, default=250); ap.add_argument("--target", type=float, default=0.99)
    ap.add_argument("--readout", default="head", choices=["head", "conj"], help="complex only: own output layer, or the conjugate of the input embedding (tied)")
    ap.add_argument("--digit_fourier", type=float, default=0.0, help="complex only: >0 stores digit embeddings as 10 frequencies around a 10-step clock, with this group-sparsity weight")
    ap.add_argument("--out_pen", type=float, default=0.0, help="any model: penalty on the size of the logits (mean of squares over answer positions)")
    ap.add_argument("--im_pen", type=float, default=0.0, help="complex models only: penalty pushing the imaginary part of every logit to zero (0 = discard it)")
    ap.add_argument("--wq", default="float", choices=["float", "pot", "tern", "fairy", "fairy2", "pot4", "potri"],
                    help="round all weight matrices: real models pot (shift) / tern; complex models fairy {+-1,+-i}, pot4 (2^e i^k), potri (parts each 0 or +-2^e)")
    ap.add_argument("--wq_scope", default="all", choices=["all", "blocks"], help="round everything, or only the blocks (embeddings and head stay float)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tag = ("" if a.im_pen == 0 else f"-impen{a.im_pen}") + ("-conj" if a.readout == "conj" else "") + ("" if a.digit_fourier == 0 else f"-dfour{a.digit_fourier}") + ("" if a.out_pen == 0 else f"-outpen{a.out_pen}") + ("" if a.wq == "float" else f"-wq{a.wq}") + ("-blk" if a.wq != "float" and a.wq_scope == "blocks" else "")
    name = f"g5_{a.task}_{a.arch}{tag}_d{a.d}_s{a.seed}"; od = os.path.join(a.out, name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    train, test = make_task(a.task, seed=0); model = build(a.arch, a.d, a.layers, a.heads, a.readout, a.digit_fourier > 0).to(dev)
    if a.wq != "float":
        assert (a.wq in ("pot", "tern")) == a.arch.startswith("real"), "pot/tern are for real models, fairy/pot4/potri for complex"
        round_weights(model, a.wq, a.wq_scope)
    cfg = vars(a) | {"kind": "complex_full", "real_params": n_real(model), "width": getattr(model.blocks[0].n1, "g", None).numel() if a.arch.startswith("cplx") else a.d}
    json.dump(cfg, open(os.path.join(od, "config.json"), "w"), indent=1)
    amp = S.amp(dev) if a.arch.startswith("real") else contextlib.nullcontext()          # complex tensors stay fp32
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd); log = open(os.path.join(od, "metrics.jsonl"), "w")
    print(f"[{name}] {cfg['real_params']/1e6:.3f}M real params, width {cfg['width']}", flush=True); t0 = time.time(); hit = None; acc = 0.0
    for s in range(a.steps):
        inp, tgt, m = S.enc_bytes([train[i] for i in rng.integers(0, len(train), a.batch)], dev)
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / 200)
        with amp:
            if a.arch.startswith("cplx"):
                o = model(inp, full=True); lg = o.real; loss = S.masked_loss(lg, tgt, m)
                if a.im_pen > 0: loss = loss + a.im_pen * ((o.imag ** 2).mean(-1) * m).sum() / m.sum().clamp(min=1)
                if a.digit_fourier > 0: loss = loss + a.digit_fourier * model.c.abs().pow(2).sum(1).sqrt().sum()
            else: lg = model(inp).float(); loss = S.masked_loss(lg, tgt, m)
            if a.out_pen > 0: loss = loss + a.out_pen * ((lg ** 2).mean(-1) * m).sum() / m.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (s + 1) % a.eval_every == 0:
            model.eval(); acc = S.accuracy_bytes(model, test, dev, max_new=8); tr = S.accuracy_bytes(model, train[:500], dev, max_new=8); model.train()
            log.write(json.dumps({"step": s + 1, "loss": round(loss.item(), 4), "train_acc": tr, "test_acc": acc, "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
            print(name, s + 1, round(loss.item(), 3), tr, acc, flush=True)
            if acc >= a.target: hit = s + 1; break
    torch.save(model.state_dict(), os.path.join(od, "model.pt"))   # for infer_bench.py
    json.dump({"hit": hit, "final_test_acc": acc, "real_params": cfg["real_params"], "steps_run": s + 1, "sec": round(time.time() - t0, 1)}, open(os.path.join(od, "final.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
