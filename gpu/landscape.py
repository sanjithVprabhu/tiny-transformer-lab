"""G11: the shape of the loss surface during training, float vs cheap (rounded) weights.

Trains the G5/G9 transformer on a task and, every --probe_every steps, measures on one fixed training batch:
  top_eig   the steepest curvature (largest Hessian eigenvalue, by power iteration on Hessian-vector products)
  trace     the total curvature (Hutchinson estimate of the Hessian trace: sum over all directions)
  ratio     top_eig / (trace / n_params): how much steeper the steepest direction is than the average one
  grad      gradient length
plus test accuracy, so the curvature can be read against the plateau and the click.
At the end it saves a 2-D slice of the surface around the final weights (two random directions, each scaled per tensor
to that tensor's size), computed through the same forward pass the model trains with, so for rounded weights it shows
the real staircase.
Question: do rounded complex weights sit in a flatter / differently shaped valley on rotation tasks than on plain addition?
Output: results/g11_<task>_<arch>[-wq<q>-blk]_d<d>_s<seed>/{probes.jsonl,slice.npz,final.json}
"""
import argparse, json, os, time
import numpy as np, torch
from complex_full import build, round_weights, n_real, make_task
import skills as S
from torch.nn.attention import sdpa_kernel, SDPBackend   # fused attention kernels have no second derivative

def rdot(a, b): return sum((x.real * y.real + x.imag * y.imag).sum() if x.is_complex() else (x * y).sum() for x, y in zip(a, b))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", default="modadd", choices=["modadd", "plain", "weekday", "clock"])
    ap.add_argument("--arch", default="cplx-rope-cmul", choices=["real-swiglu", "cplx-rope-cmul"]); ap.add_argument("--wq", default="float")
    ap.add_argument("--wq_scope", default="blocks"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--heads", type=int, default=4); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--probe_every", type=int, default=250); ap.add_argument("--power_iters", type=int, default=20); ap.add_argument("--hutch", type=int, default=8)
    ap.add_argument("--grid", type=int, default=15); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tag = "" if a.wq == "float" else f"-wq{a.wq}" + ("-blk" if a.wq_scope == "blocks" else "")
    name = f"g11_{a.task}_{a.arch}{tag}_d{a.d}_s{a.seed}"; od = os.path.join(a.out, name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    train, test = make_task(a.task, seed=0); model = build(a.arch, a.d, a.layers, a.heads).to(dev)
    if a.wq != "float": round_weights(model, a.wq, a.wq_scope)
    cx = a.arch.startswith("cplx"); params = [p for p in model.parameters() if p.requires_grad]; npar = n_real(model)
    def loss_on(inp, tgt, m): return S.masked_loss(model(inp, full=True).real if cx else model(inp).float(), tgt, m)
    fixed = S.enc_bytes([train[i] for i in np.random.default_rng(99).integers(0, len(train), 512)], dev)
    def hvp(v):
        with sdpa_kernel(SDPBackend.MATH):
            g = torch.autograd.grad(loss_on(*fixed), params, create_graph=True)
            return [h.detach() for h in torch.autograd.grad(rdot(g, v), params)]
    def randv(): return [torch.randn_like(p) for p in params]
    def probe():
        v = randv(); nv = rdot(v, v).sqrt(); v = [x / nv for x in v]; lam = 0.0
        for _ in range(a.power_iters):
            hv = hvp(v); lam = rdot(v, hv).item(); n = rdot(hv, hv).sqrt(); v = [x / (n + 1e-12) for x in hv]
        tr = 0.0
        for _ in range(a.hutch):     # Rademacher probes: E[z.Hz] = trace
            z = [torch.where(torch.rand_like(p.real if p.is_complex() else p) < 0.5, -1.0, 1.0).to(p.dtype) if not p.is_complex()
                 else torch.complex(torch.where(torch.rand_like(p.real) < 0.5, -1.0, 1.0), torch.where(torch.rand_like(p.real) < 0.5, -1.0, 1.0)) for p in params]
            tr += rdot(z, hvp(z)).item() / a.hutch
        g = torch.autograd.grad(loss_on(*fixed), params); gn = rdot(g, g).sqrt().item()
        return {"top_eig": round(lam, 4), "trace": round(tr, 2), "ratio": round(lam / (tr / npar), 1) if tr > 0 else None, "grad": round(gn, 4)}
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.98), weight_decay=a.wd); log = open(os.path.join(od, "probes.jsonl"), "w"); t0 = time.time()
    for s in range(a.steps):
        inp, tgt, m = S.enc_bytes([train[i] for i in rng.integers(0, len(train), a.batch)], dev)
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / 200)
        loss = loss_on(inp, tgt, m); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if (s + 1) % a.probe_every == 0:
            model.eval(); acc = S.accuracy_bytes(model, test[:500], dev, max_new=8); model.train()
            rec = {"step": s + 1, "loss": round(loss.item(), 4), "test_acc": acc, **probe(), "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(name, rec, flush=True)
    # 2-D slice around the final weights
    base = [p.detach().clone() for p in params]
    def unit_dir():
        d = randv(); return [x * (b.abs().norm() / (x.abs().norm() + 1e-12)) for x, b in zip(d, base)]
    d1, d2 = unit_dir(), unit_dir(); ax = np.linspace(-1, 1, a.grid); Z = np.zeros((a.grid, a.grid))
    with torch.no_grad():
        for i, u in enumerate(ax):
            for j, w in enumerate(ax):
                for p, b, x, y in zip(params, base, d1, d2): p.copy_(b + u * x + w * y)
                Z[i, j] = loss_on(*fixed).item()
        for p, b in zip(params, base): p.copy_(b)
    np.savez(os.path.join(od, "slice.npz"), axis=ax, loss=Z)
    json.dump({"steps_run": a.steps, "real_params": npar, "final_test_acc": acc, "sec": round(time.time() - t0, 1)}, open(os.path.join(od, "final.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
