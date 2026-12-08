"""Adaptive data mixing on real text domains, at GPU scale (PyTorch).

Question: does choosing what to train on, from the held-out loss of each domain, reach a target loss in fewer steps
than a uniform mix? And does a reference model ("excess loss", DoReMi-style) fix the failure we saw on CPU, where raw
loss chases unlearnable noise and a progress gate is fooled by redundant text?

Domains (see prepare_data.py): prose, code, maths (the target: mean held-out loss of these three), noise, repeat.

Arms (--arm):
  uniform  : equal share for every domain
  loss     : p ∝ L_d                               (held-out loss of each domain)
  hybrid   : p ∝ L_d * (1 + relative drop since the last check)
  gated    : p ∝ L_d, but only for domains whose loss fell > 2% over the last 4 checks (others get the floor)
  excess   : p ∝ max(L_d - L_ref_d, 0)  where L_ref comes from a reference run (--ref path/final.json)
  plateau  : p ∝ excess_d * (1 + relative drop) * (1 + stalled_d), stalled = no drop > 2% over 4 checks while the excess is
             above the median: keeps feeding a domain that is still far from the reference but has paused (needs --ref)
  ref      : a uniform run whose final per-domain losses are used as L_ref by 'excess'  (same as uniform, shorter)
Every arm gives each domain at least --floor share. Weights are re-set every --every_k steps.

Outputs (results/<run_name>/): config.json, metrics.jsonl (one line per eval), final.json.
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

DOMAINS = ["prose", "code", "maths", "noise", "repeat"]; TARGET = ["prose", "code", "maths"]
SIZES = {  # byte-level vocab (256) so params ~ 12 * L * d^2
    "tiny":   dict(n_layer=4,  n_head=4,  d=256),    # ~3M   (smoke test, CPU ok)
    "small":  dict(n_layer=6,  n_head=6,  d=384),    # ~11M
    "medium": dict(n_layer=12, n_head=12, d=768),    # ~85M
}

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.ln1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.ln2 = nn.LayerNorm(d); s.up = nn.Linear(d, 4 * d, bias=False); s.down = nn.Linear(4 * d, d, bias=False)
    def forward(s, x):
        B, T, D = x.shape; q, k, v = s.qkv(s.ln1(x)).split(D, 2)
        q, k, v = (t.view(B, T, s.h, D // s.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + s.o(y); return x + s.down(F.gelu(s.up(s.ln2(x))))

class GPT(nn.Module):
    def __init__(s, n_layer, n_head, d, ctx):
        super().__init__(); s.tok = nn.Embedding(256, d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)]); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, 256, bias=False)
        s.apply(lambda m: nn.init.normal_(m.weight, 0, 0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)
    def forward(s, idx, tgt=None, reduction="mean"):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in s.blocks: x = b(x)
        logits = s.head(s.ln(x))
        if tgt is None: return logits
        return F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1), reduction=reduction)

class Data:
    def __init__(s, ctx, device, seed):
        s.ctx, s.dev = ctx, device; s.rng = np.random.default_rng(seed)
        s.tr = {d: np.memmap(f"data/{d}/train.bin", dtype=np.uint8, mode="r") for d in DOMAINS if d != "noise"}
        s.va = {d: np.memmap(f"data/{d}/val.bin", dtype=np.uint8, mode="r") for d in DOMAINS if d != "noise"}
        r = np.random.default_rng(1234); s.val = {d: s._take(d, 16, r, val=True) for d in DOMAINS}   # fixed held-out batches
    def _take(s, d, n, rng, val=False):
        if d == "noise": a = rng.integers(0, 256, (n, s.ctx + 1))
        else:
            src = (s.va if val and d != "repeat" else s.tr)[d]; st = rng.integers(0, len(src) - s.ctx - 1, n)
            a = np.stack([src[i:i + s.ctx + 1] for i in st]).astype(np.int64)
        t = torch.from_numpy(np.asarray(a, dtype=np.int64)).to(s.dev); return t[:, :-1].contiguous(), t[:, 1:].contiguous()
    def batch(s, w, n):
        counts = s.rng.multinomial(n, w); xs, ys = [], []
        for d, c in zip(DOMAINS, counts):
            if c: x, y = s._take(d, int(c), s.rng); xs.append(x); ys.append(y)
        return torch.cat(xs), torch.cat(ys)

@torch.no_grad()
def val_losses(model, data, amp):
    model.eval(); out = {}
    for d in DOMAINS:
        x, y = data.val[d]
        with amp: out[d] = float(model(x, y))
    model.train(); return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="uniform", choices=["uniform", "loss", "hybrid", "gated", "excess", "plateau", "ref"])
    ap.add_argument("--size", default="small", choices=list(SIZES)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5000); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4); ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--every_k", type=int, default=50); ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--floor", type=float, default=0.03)
    ap.add_argument("--ref", default=None, help="final.json of a 'ref' run (needed for --arm excess)")
    ap.add_argument("--out", default="results"); ap.add_argument("--name", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.autocast("cpu", enabled=False)   # T4: fp32
    name = a.name or f"{a.size}_{a.arm}_s{a.seed}"; od = os.path.join(a.out, name); os.makedirs(od, exist_ok=True)
    json.dump({**vars(a), "device": dev, "torch": torch.__version__}, open(f"{od}/config.json", "w"), indent=1)
    model = GPT(**SIZES[a.size], ctx=a.ctx).to(dev); nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    data = Data(a.ctx, dev, a.seed); nd = len(DOMAINS); w = np.ones(nd) / nd; prev = None; hist = []
    ref = json.load(open(a.ref))["val"] if a.arm in ("excess", "plateau") else None
    log = open(f"{od}/metrics.jsonl", "w"); t0 = time.time()
    print(f"[{name}] {nparams/1e6:.1f}M params on {dev}", flush=True)
    for step in range(a.steps):
        if a.arm not in ("uniform", "ref") and step % a.every_k == 0:
            L = np.array([v for v in val_losses(model, data, amp).values()]); hist.append(L)
            if a.arm == "loss": sc = L.copy()
            elif a.arm == "hybrid": sc = L * (1 + (np.maximum(prev - L, 0) / np.maximum(prev, 1e-9) if prev is not None else 0))
            elif a.arm == "gated": sc = np.where((hist[-5] - L) / np.maximum(hist[-5], 1e-9) > 0.02, L, 0.0) if len(hist) > 4 else L.copy()
            elif a.arm == "excess": sc = np.maximum(L - np.array([ref[d] for d in DOMAINS]), 0)
            elif a.arm == "plateau":   # excess loss (guards noise and repeat) x recent progress, plus a bonus for domains that are stalled but still far from the reference
                ex = np.maximum(L - np.array([ref[d] for d in DOMAINS]), 0)
                rel = np.maximum(prev - L, 0) / np.maximum(prev, 1e-9) if prev is not None else np.zeros(nd)
                stalled = ((hist[-5] - L) / np.maximum(hist[-5], 1e-9) <= 0.02) & (ex > np.median(ex)) if len(hist) > 4 else np.zeros(nd, bool)
                sc = ex * (1 + rel) * (1 + stalled)
            prev = L
            if sc.sum() <= 0: sc = np.ones(nd)
            w = (1 - nd * a.floor) * sc / sc.sum() + a.floor
        lr = a.lr * min(1, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / a.steps))))
        for g in opt.param_groups: g["lr"] = lr
        x, y = data.batch(w, a.batch)
        with amp: loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            v = val_losses(model, data, amp); rec = {"step": step + 1, "time_s": round(time.time() - t0, 1), "lr": lr, "train_loss": round(float(loss), 4),
                                                   "val": {k: round(x_, 4) for k, x_ in v.items()}, "target_mean": round(float(np.mean([v[d] for d in TARGET])), 4),
                                                   "weights": dict(zip(DOMAINS, np.round(w, 3).tolist()))}
            log.write(json.dumps(rec) + "\n"); log.flush()
    json.dump({"name": name, "params": nparams, "val": rec["val"], "target_mean": rec["target_mean"], "steps": a.steps, "time_s": rec["time_s"]},
              open(f"{od}/final.json", "w"), indent=1)
    print(f"[{name}] done: target_mean {rec['target_mean']}  ({rec['time_s']}s)", flush=True)

if __name__ == "__main__":
    main()
