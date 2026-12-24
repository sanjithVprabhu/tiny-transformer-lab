"""Best small model (add-on): combine the three things that worked separately and measure quality, size and speed together.

Same task and size as the suite's G10 (byte-level language model on prose + code + maths, d 256, 4 layers, ctx 128,
5000 steps, same evaluation), so the numbers compare directly with G10.
Arms (3 seeds each):
  real                    normal float transformer (control)
  real-sphere             + sphere: token and position vectors kept at length 1 x learned scale (as G20 / nGPT)
  cplx-potri              complex transformer, block weights shift-only ~9 bits per complex weight (G10)
  cplx-potri-sphere       compressed complex + sphere on the token table
  real-kd                 normal model trained half on labels, half on a bigger teacher's answers (distillation)
  cplx-potri-sphere-kd    THE RECIPE: compressed complex + sphere + distillation
Teacher: normal float transformer d 384, 6 layers, 10000 steps (trained once, shared by the -kd arms).
Measured: validation bits per byte per domain; learning curve (to count steps needed to reach the control's quality);
storage in MB (float weights counted at 16 bits, potri block weights at 9 bits per complex weight); training seconds
per step and inference tokens per second (both measured while other jobs share the GPU, so treat speed as rough; G18 is
the proper speed benchmark). Respects C:\\ttl\\PAUSED. The repo code is imported read-only.
"""
import argparse, json, math, os, sys, time, traceback
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.nn.utils.parametrize as P
REPO = r"C:\ttl\repo\gpu"; sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g23x"))
os.chdir(REPO)
from complex_full import build, round_weights, n_real
from modal_suite import Sphere
import typo_distill as TD
HERE = os.path.dirname(os.path.abspath(__file__)); FLAG = r"C:\ttl\PAUSED"; OUT = os.path.join(HERE, "results")
DOMAINS = ["prose", "code", "maths"]
C = dict(d=256, layers=4, heads=4, ctx=128, batch=64, steps=5000, lr=1e-3, wd=0.1, eval_every=250, eval_batches=20, t_d=384, t_layers=6, t_steps=10000)
ARMS = ["real", "real-sphere", "cplx-potri", "cplx-potri-sphere", "real-kd", "cplx-potri-sphere-kd"]

class CSphere(nn.Module):   # complex rows kept at length 1 x learned scale
    def __init__(s): super().__init__(); s.scale = nn.Parameter(torch.tensor(1.0))
    def forward(s, W): return s.scale * W / torch.sqrt((W.real ** 2 + W.imag ** 2).sum(-1, keepdim=True)).clamp_min(1e-8)

def check():
    if os.path.exists(FLAG): raise TD.Paused()

tr = {d: np.memmap(f"data/{d}/train.bin", dtype=np.uint8, mode="r") for d in DOMAINS}
va = {d: np.memmap(f"data/{d}/val.bin", dtype=np.uint8, mode="r") for d in DOMAINS}
def batch(src, n, r, dev):
    xs = []
    for _ in range(n):
        arr = src[DOMAINS[r.integers(len(DOMAINS))]] if isinstance(src, dict) else src
        i = r.integers(0, len(arr) - C["ctx"] - 1); xs.append(torch.from_numpy(np.array(arr[i:i + C["ctx"] + 1], dtype=np.int64)))
    x = torch.stack(xs).to(dev); return x[:, :-1], x[:, 1:]

def make(arm, d, layers, seed, dev):
    torch.manual_seed(seed); cx = arm.startswith("cplx")
    m = build("cplx-rope-cmul" if cx else "real-swiglu", d, layers, C["heads"], ctx=C["ctx"]).to(dev)
    if "potri" in arm: round_weights(m, "potri", "blocks")
    if "sphere" in arm:
        if cx: P.register_parametrization(m, "E", CSphere())
        else: P.register_parametrization(m.tok, "weight", Sphere()); P.register_parametrization(m.pos, "weight", Sphere())
    m = m.to(dev); fwd = (lambda x: m(x, full=True).real) if cx else (lambda x: m(x).float()); return m, fwd

@torch.no_grad()
def evaluate(m, fwd, dev):
    m.eval(); out = {}
    for d in DOMAINS:
        r = np.random.default_rng(1234); tot = 0.0
        for _ in range(C["eval_batches"]):
            x, y = batch(va[d], C["batch"], r, dev); tot += F.cross_entropy(fwd(x).reshape(-1, 256), y.reshape(-1)).item()
        out[d] = round(tot / C["eval_batches"] / math.log(2), 4)
    m.train(); out["mean"] = round(float(np.mean([out[d] for d in DOMAINS])), 4); return out

def storage_mb(m, arm):
    """Deployed size: potri block weights at 9 bits per complex weight, everything else at 16 bits per real number."""
    bits = 0
    block_ids = {id(p) for b in m.blocks for mod in b.modules() for p in mod.parameters(recurse=False)} if "potri" in arm else set()
    for p in m.parameters():
        if id(p) in block_ids and p.dim() == 2: bits += p.numel() * 9
        else: bits += p.numel() * (2 if p.is_complex() else 1) * 16
    return round(bits / 8 / 1e6, 3)

@torch.no_grad()
def infer_speed(m, fwd, dev):
    m.eval(); x = torch.randint(0, 256, (C["batch"], C["ctx"]), device=dev)
    for _ in range(3): fwd(x)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20): fwd(x)
    torch.cuda.synchronize(); m.train(); return round(20 * C["batch"] * C["ctx"] / (time.time() - t))

def teacher(dev):
    tp = os.path.join(OUT, "teacher"); os.makedirs(tp, exist_ok=True); m, fwd = make("real", C["t_d"], C["t_layers"], 1000, dev)
    if os.path.exists(os.path.join(tp, "model.pt")): m.load_state_dict(torch.load(os.path.join(tp, "model.pt"), map_location=dev)); m.eval(); return m, fwd
    opt = torch.optim.AdamW(m.parameters(), lr=C["lr"], betas=(0.9, 0.98), weight_decay=C["wd"]); rng = np.random.default_rng(1000)
    for s in range(C["t_steps"]):
        for g in opt.param_groups: g["lr"] = C["lr"] * min(1, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / C["t_steps"])))
        x, y = batch(tr, C["batch"], rng, dev); loss = F.cross_entropy(fwd(x).reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if (s + 1) % 100 == 0: check()
    ev = evaluate(m, fwd, dev); torch.save(m.state_dict(), os.path.join(tp, "model.pt"))
    json.dump({"val_bpb": ev, "real_params": n_real(m), "storage_mb": storage_mb(m, "real")}, open(os.path.join(tp, "final.json"), "w"), indent=1)
    print("teacher", ev, flush=True); m.eval(); return m, fwd

def run(arm, seed, dev, cache):
    od = os.path.join(OUT, f"{arm}_s{seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): return
    if arm.endswith("-kd") and "t" not in cache: cache["t"] = teacher(dev)
    m, fwd = make(arm, C["d"], C["layers"], seed, dev); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=C["lr"], betas=(0.9, 0.98), weight_decay=C["wd"]); curve = []; t0 = time.time()
    for s in range(C["steps"]):
        for g in opt.param_groups: g["lr"] = C["lr"] * min(1, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / C["steps"])))
        x, y = batch(tr, C["batch"], rng, dev); z = fwd(x).reshape(-1, 256); loss = F.cross_entropy(z, y.reshape(-1))
        if arm.endswith("-kd"):
            with torch.no_grad(): t = F.log_softmax(cache["t"][1](x).reshape(-1, 256), -1)
            loss = 0.5 * loss + 0.5 * F.kl_div(F.log_softmax(z, -1), t, log_target=True, reduction="batchmean")
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if (s + 1) % 100 == 0: check()
        if (s + 1) % C["eval_every"] == 0 or s + 1 == C["steps"]: curve.append([s + 1, evaluate(m, fwd, dev)["mean"]])
    train_sec = time.time() - t0; ev = evaluate(m, fwd, dev)
    res = {"arm": arm, "seed": seed, "val_bpb": ev, "real_params": n_real(m), "storage_mb": storage_mb(m, arm), "train_sec": round(train_sec, 1),
           "sec_per_step": round(train_sec / C["steps"], 4), "infer_tok_per_sec": infer_speed(m, fwd, dev), "curve": curve}
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--after", type=int, nargs="*", default=[]); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); dev = "cuda"
    seeds = (0, 1, 2)
    if a.smoke: OUT = os.path.join(HERE, "smoke"); C.update(steps=60, t_steps=60, eval_every=30, eval_batches=2); seeds = (0,)
    elif a.after:
        import psutil
        while any(psutil.pid_exists(p) for p in a.after): time.sleep(120)
    os.makedirs(OUT, exist_ok=True); cache = {}
    for s in seeds:
        for arm in ARMS:
            while True:
                while os.path.exists(FLAG): time.sleep(60)
                try: run(arm, s, dev, cache); break
                except TD.Paused: print("paused; GPU freed, waiting", flush=True); cache.clear()
                except Exception: traceback.print_exc(); print("FAILED", arm, s, flush=True); break
                finally: torch.cuda.empty_cache()
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
