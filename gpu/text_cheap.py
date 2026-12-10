"""G10: cheap weights on real text: the iFairy question at small scale.

Byte-level language model (vocab 256) trained on prose + code + maths (data/<domain>/train.bin from prepare_data.py),
the same transformers as G5/G9 (complex_full.py), with the block weights rounded as BitNet / iFairy do it
(embeddings and output head stay full precision; --wq_scope all rounds those too).

Arms (--arm):
  real          real float transformer (SwiGLU)                          control
  real-tern     real, block weights in s*{-1,0,+1}       (BitNet b1.58)  1.58 bits
  real-pot      real, block weights sign*s*2^e           (shift)         4 bits
  cplx          complex float transformer (RoPE, complex-multiply FFN)   control
  cplx-fairy2   complex, block weights in {+-1,+-i} with iFairy's two scales   2 bits
  cplx-potri    complex, real and imaginary parts each 0 or +-2^e (shift-only) ~9 bits
Complex widths are matched to the real model's parameter count.
Metric: validation bits per byte on each domain (lower is better), logged every --eval_every steps.
Output: results/g10_<arm>_<scope>_d<d>_s<seed>/{metrics.jsonl,final.json}
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from complex_full import build, round_weights, n_real

ARMS = {"real": ("real-swiglu", "float"), "real-tern": ("real-swiglu", "tern"), "real-pot": ("real-swiglu", "pot"),
        "cplx": ("cplx-rope-cmul", "float"), "cplx-fairy2": ("cplx-rope-cmul", "fairy2"), "cplx-potri": ("cplx-rope-cmul", "potri")}
DOMAINS = ["prose", "code", "maths"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default="cplx-potri", choices=list(ARMS)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=20); ap.add_argument("--wq_scope", default="blocks", choices=["blocks", "all"])
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    arch, wq = ARMS[a.arm]; name = f"g10_{a.arm}_{a.wq_scope}_d{a.d}_s{a.seed}"; od = os.path.join(a.out, name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    tr = {d: np.memmap(f"{a.data}/{d}/train.bin", dtype=np.uint8, mode="r") for d in DOMAINS}
    va = {d: np.memmap(f"{a.data}/{d}/val.bin", dtype=np.uint8, mode="r") for d in DOMAINS}
    def batch(src, n, r):
        xs = []
        for _ in range(n):
            arr = src[DOMAINS[r.integers(len(DOMAINS))]] if isinstance(src, dict) else src
            i = r.integers(0, len(arr) - a.ctx - 1); xs.append(torch.from_numpy(np.array(arr[i:i + a.ctx + 1], dtype=np.int64)))
        x = torch.stack(xs).to(dev); return x[:, :-1], x[:, 1:]
    model = build(arch, a.d, a.layers, a.heads, ctx=a.ctx).to(dev)
    if wq != "float": round_weights(model, wq, a.wq_scope)
    cx = arch.startswith("cplx")
    def logits(x): return model(x, full=True).real if cx else model(x).float()
    @torch.no_grad()
    def evaluate():
        model.eval(); out = {}
        for d in DOMAINS:
            r = np.random.default_rng(1234); tot = 0.0
            for _ in range(a.eval_batches):
                x, y = batch(va[d], a.batch, r); tot += F.cross_entropy(logits(x).reshape(-1, 256), y.reshape(-1)).item()
            out[d] = round(tot / a.eval_batches / math.log(2), 4)        # bits per byte
        model.train(); out["mean"] = round(float(np.mean([out[d] for d in DOMAINS])), 4); return out
    cfg = vars(a) | {"kind": "text_cheap", "arch": arch, "wq": wq, "real_params": n_real(model)}; json.dump(cfg, open(os.path.join(od, "config.json"), "w"), indent=1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd); log = open(os.path.join(od, "metrics.jsonl"), "w"); t0 = time.time()
    print(f"[{name}] {cfg['real_params']/1e6:.2f}M real params", flush=True)
    for s in range(a.steps):
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        x, y = batch(tr, a.batch, rng); loss = F.cross_entropy(logits(x).reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (s + 1) % a.eval_every == 0 or s + 1 == a.steps:
            ev = evaluate(); log.write(json.dumps({"step": s + 1, "train_loss": round(loss.item(), 4), **ev, "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
            print(name, s + 1, ev, flush=True)
    with torch.no_grad():   # byte embedding table, for embed_geometry.py
        tok = model.tok.weight if hasattr(model, "tok") else model.table()
        tok = torch.cat([tok.real, tok.imag], 1) if tok.is_complex() else tok
        np.save(os.path.join(od, "tok_emb.npy"), tok.detach().float().cpu().numpy())
    torch.save(model.state_dict(), os.path.join(od, "model.pt"))   # for infer_bench.py
    json.dump({"val_bpb": ev, "real_params": cfg["real_params"], "steps_run": a.steps, "sec": round(time.time() - t0, 1)}, open(os.path.join(od, "final.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
