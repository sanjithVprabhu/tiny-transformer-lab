"""G4: does multiplying hidden units as complex numbers help a transformer on tasks with cyclic structure?

CPU finding: on a + b mod 59, a complex z^2 network learned ~3x faster than real ones (even with 40% fewer parameters),
and a real network with the paired 'complex square' activation got most of the gain. Inside the tiny transformer, a
complex-multiply feed-forward block gave nothing on worked (non-cyclic) addition. This test asks the in-between question.

Feed-forward variants (--ffn), parameters matched (gated variants use hidden = 8d/3, GELU uses 4d):
  gelu     : down(gelu(up(x)))                                    the standard GPT block
  swiglu   : down(silu(g) * u)                                    Llama-style
  bilinear : down(g * u)                                          plain multiplication (control)
  cglu     : down(complex(g1, g2) * complex(u1, u2))              pairs of units multiplied as complex numbers:
             (g1 u1 - g2 u2, g1 u2 + g2 u1); angles add, so rotations compose
Tasks (--task), byte-level, exact-match accuracy on held-out items:
  modadd  : "a+b%97="  -> (a+b) mod 97          half of the 9,409 pairs train, half test     (pure rotation)
  clock   : "07:45+13:30=" -> "21:15"           50k training pairs out of ~2M, 2k test       (rotation with carries)
  weekday : "Tue+17=" -> "Fri"                  half of the 7 x 365 pairs train               (rotation mod 7)
  plain   : "347+589=" -> "936"                 50k training pairs, 2k test                   (non-cyclic control)
Metric: steps until test accuracy >= --target (default 0.99), checked every --eval_every steps, up to --steps.
Output: results/g4_<task>_<ffn>_wd<wd>_s<seed>/{config,metrics.jsonl,final}.json
"""
import argparse, json, os, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import skills as S

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
def make_task(task, seed):
    r = np.random.default_rng(seed)
    if task == "modadd":
        allp = [(f"{a}+{b}%97=", str((a + b) % 97)) for a in range(97) for b in range(97)]; idx = r.permutation(len(allp)); h = len(allp) // 2
        return [allp[i] for i in idx[:h]], [allp[i] for i in idx[h:h + 2000]]
    if task == "weekday":
        allp = [(f"{d}+{k}=", DAYS[(i + k) % 7]) for i, d in enumerate(DAYS) for k in range(365)]; idx = r.permutation(len(allp)); h = len(allp) // 2
        return [allp[i] for i in idx[:h]], [allp[i] for i in idx[h:]]
    def item():
        if task == "clock":
            t, d = int(r.integers(0, 1440)), int(r.integers(0, 1440)); s = (t + d) % 1440
            return (f"{t//60:02d}:{t%60:02d}+{d//60:02d}:{d%60:02d}=", f"{s//60:02d}:{s%60:02d}")
        a, b = int(r.integers(100, 1000)), int(r.integers(100, 1000)); return (f"{a}+{b}=", str(a + b))
    train = list({item() for _ in range(52000)})[:50000]; seen = set(train); test = []
    while len(test) < 2000:
        x = item()
        if x not in seen: test.append(x); seen.add(x)
    return train, test

class FFN(nn.Module):
    def __init__(s, d, kind):
        super().__init__(); s.kind = kind
        if kind == "gelu": s.up = nn.Linear(d, 4 * d, bias=False); s.down = nn.Linear(4 * d, d, bias=False)
        else:
            h = int(8 * d / 3) // 2 * 2; s.g = nn.Linear(d, h, bias=False); s.u = nn.Linear(d, h, bias=False); s.down = nn.Linear(h, d, bias=False)
    def forward(s, x):
        if s.kind == "gelu": return s.down(F.gelu(s.up(x)))
        g, u = s.g(x), s.u(x)
        if s.kind == "swiglu": return s.down(F.silu(g) * u)
        if s.kind == "bilinear": return s.down(g * u)
        g1, g2 = g.chunk(2, -1); u1, u2 = u.chunk(2, -1)
        return s.down(torch.cat([g1 * u1 - g2 * u2, g1 * u2 + g2 * u1], -1))

class Block(nn.Module):
    def __init__(s, d, h, kind):
        super().__init__(); s.h = h; s.ln1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.ln2 = nn.LayerNorm(d); s.ffn = FFN(d, kind)
    def forward(s, x):
        B, T, D = x.shape; q, k, v = s.qkv(s.ln1(x)).split(D, 2)
        q, k, v = (t.view(B, T, s.h, D // s.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + s.o(y); return x + s.ffn(s.ln2(x))

class Net(nn.Module):
    def __init__(s, kind, d=256, layers=4, heads=4, ctx=32):
        super().__init__(); s.tok = nn.Embedding(256, d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.ModuleList([Block(d, heads, kind) for _ in range(layers)]); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, 256, bias=False)
        s.apply(lambda m: nn.init.normal_(m.weight, 0, 0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)
    def forward(s, idx):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in s.blocks: x = b(x)
        return s.head(s.ln(x))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="modadd", choices=["modadd", "clock", "weekday", "plain"])
    ap.add_argument("--ffn", default="cglu", choices=["gelu", "swiglu", "bilinear", "cglu"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--eval_every", type=int, default=250); ap.add_argument("--target", type=float, default=0.99)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    name = f"g4_{a.task}_{a.ffn}_wd{a.wd}_s{a.seed}"; od = os.path.join(a.out, name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    json.dump(vars(a), open(os.path.join(od, "config.json"), "w"), indent=1)
    train, test = make_task(a.task, seed=0)
    model = Net(a.ffn, a.d, a.layers).to(dev); n = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd); log = open(os.path.join(od, "metrics.jsonl"), "w"); t0 = time.time(); hit = None; acc = 0.0
    print(f"[{name}] {n/1e6:.2f}M params, {len(train)} train / {len(test)} test", flush=True)
    for s in range(a.steps):
        inp, tgt, m = S.enc_bytes([train[i] for i in rng.integers(0, len(train), a.batch)], dev)
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / 200)
        with S.amp(dev):
            loss = S.masked_loss(model(inp).float(), tgt, m)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (s + 1) % a.eval_every == 0:
            model.eval(); acc = S.accuracy_bytes(model, test, dev, max_new=8); tr = S.accuracy_bytes(model, train[:500], dev, max_new=8); model.train()
            log.write(json.dumps({"step": s + 1, "loss": round(loss.item(), 4), "train_acc": tr, "test_acc": acc, "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
            print(name, s + 1, round(loss.item(), 3), tr, acc, flush=True)
            if acc >= a.target: hit = s + 1; break
    json.dump({"hit": hit, "final_test_acc": acc, "params": n, "steps_run": s + 1, "sec": round(time.time() - t0, 1)}, open(os.path.join(od, "final.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
