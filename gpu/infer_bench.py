"""G18: inference benchmark of every trained model the suite saved (model.pt + config.json): how accurate, how fast, how big.

For each run folder with a saved model (G5/G9 complex_full, G10 text_cheap, G13 physics_tf, G17 llm_numbers):
  accuracy        exact-match test accuracy (tasks), bits per byte (text models) or number accuracy (G17), re-measured
  check_cheap     for rounded models: share of weights that really are in their cheap set after export (1.0 = all)
  params          parameters (real numbers)
  fp32_mb         weight memory stored as 32-bit floats
  packed_mb       weight memory at the stored bit width (rounded tensors at their bits per weight, the rest fp32):
                  what a shift / swap inference engine would load
  latency_ms      one forward pass on one prompt (median of 50)
  throughput      prompts per second at batch 256
  gen_tok_s       greedy generation, batch 1, tokens per second (task and text models)
Note: rounded weights run here through ordinary float kernels, so their speed equals the float models'. A real gain needs
a shift / swap kernel; packed_mb is the memory such an engine would read, which is what limits speed on most hardware.
Usage: python infer_bench.py results           -> results/INFERENCE.md + results/inference.json
"""
import glob, json, math, os, sys, time
import numpy as np, torch
import torch.nn.utils.parametrize as P

BITS = {"pot": 4, "tern": 1.58, "fairy": 2, "fairy2": 2, "pot4": 5, "potri": 9, "psk8": 3, "psk16": 4, "apsk8": 6, "apsk16": 7}

def dev(): return "cuda" if torch.cuda.is_available() else "cpu"

def timeit(fn, n=50):
    for _ in range(5): fn()
    if dev() == "cuda": torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn()
        if dev() == "cuda": torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))

def load(run):
    cfg = json.load(open(os.path.join(run, "config.json"))); kind = cfg.get("kind"); D = dev()
    if kind == "complex_full":
        from complex_full import build, round_weights
        m = build(cfg["arch"], cfg["d"], cfg["layers"], cfg["heads"], cfg.get("readout", "head"), cfg.get("digit_fourier", 0) > 0)
        if cfg.get("wq", "float") != "float": round_weights(m, cfg["wq"], cfg.get("wq_scope", "all"))
    elif kind == "physics_tf":
        from complex_full import build; import physics_tf as PT
        m = build("real-swiglu", cfg["d"], cfg["layers"], cfg["heads"])
        if cfg["arm"] in ("ring", "box"): P.register_parametrization(m.tok, "weight", PT.Digits(cfg["arm"], m.tok.weight.shape[1]))
        if cfg["arm"] == "sphere": P.register_parametrization(m.tok, "weight", PT.Sphere())
    elif kind == "text_cheap":
        from complex_full import build, round_weights
        m = build(cfg["arch"], cfg["d"], cfg["layers"], cfg["heads"], ctx=cfg["ctx"])
        if cfg.get("wq", "float") != "float": round_weights(m, cfg["wq"], cfg.get("wq_scope", "blocks"))
    elif kind == "llm_numbers":
        import llm_numbers as LN; m = LN.build(cfg)
    elif kind == "modal":
        import modal_suite as MS; m, _ = MS.build(cfg)
    elif kind == "byte_gpt":   # G23 students (plain / tuner / RoPE positions)
        import absurd_text as AT
        m = AT.RopeGPT(cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"], cfg["seed"], cfg["pos"]) if cfg["pos"].startswith("rope") else AT.GPT(cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"], cfg["seed"], pos=cfg["pos"])
    else: return None, cfg
    sd = torch.load(os.path.join(run, "model.pt"), map_location="cpu")
    if kind == "llm_numbers" and cfg["arm"] == "collapse": m.collapsed = True
    m.load_state_dict(sd); return m.to(D).eval(), cfg

@torch.no_grad()
def export_and_check(m, cfg):
    """Materialise rounded weights (as an inference engine would store them) and check they are in the cheap set."""
    wq = cfg.get("wq", "pot" if cfg.get("arm") == "pot" else "float"); n_cheap = n_all = 0; cheap_numel = 0
    for mod in list(m.modules()):
        if not P.is_parametrized(mod): continue
        for name in list(mod.parametrizations.keys()):
            W = getattr(mod, name).detach(); P.remove_parametrizations(mod, name, leave_parametrized=True)
            if wq == "float": continue
            parts = [W.real, W.imag] if W.is_complex() else [W]; s = max(p.abs().max().item() for p in parts) or 1.0
            for p in parts:
                x = p.abs() / s; nz = x[x > 1e-12]; e = torch.log2(nz)
                if wq in ("pot", "potri", "pot4"): ok = (torch.abs(e - e.round()) < 1e-3).sum().item() + (x <= 1e-12).sum().item()
                else: ok = p.numel() if len(torch.unique((p * 1e4).round())) <= 64 else 0          # few distinct values
                n_cheap += ok; n_all += p.numel()
            cheap_numel += W.numel()
    return (n_cheap / n_all if n_all else None), cheap_numel

def sizes(m, cfg, cheap_numel):
    n = sum(p.numel() * (2 if p.is_complex() else 1) for p in m.parameters()); fp32 = n * 4 / 2 ** 20
    wq = cfg.get("wq", "pot" if cfg.get("arm") == "pot" else "float")
    if wq == "float" or not cheap_numel: return n, fp32, fp32
    cx = cfg.get("arch", "").startswith("cplx"); bits = BITS.get(wq, 32); per = 1 if cx else 1   # complex sets: bits per complex number
    rest = n - cheap_numel * (2 if cx else 1)
    return n, fp32, (cheap_numel * bits / 8 + rest * 4) / 2 ** 20

@torch.no_grad()
def bench(run):
    m, cfg = load(run)
    if m is None: return None
    D = dev(); kind = cfg["kind"]
    if D == "cuda": torch.cuda.reset_peak_memory_stats(); base_mem = torch.cuda.memory_allocated()
    frac, cheap_numel = export_and_check(m, cfg); n, fp32, packed = sizes(m, cfg, cheap_numel); r = {"run": os.path.basename(run), "kind": kind}
    if kind in ("complex_full", "physics_tf"):
        import skills as S; from complex_full import make_task
        _, test = make_task(cfg["task"], seed=0); items = test[:500]; r["accuracy"] = S.accuracy_bytes(m, items, D, max_new=8)
        prompt = torch.tensor([[S.BOS] + list(items[0][0].encode())], device=D); fwd = lambda x: m(x)
    elif kind == "text_cheap":
        va = np.memmap(os.path.join("data", "prose", "val.bin"), dtype=np.uint8, mode="r") if os.path.exists("data/prose/val.bin") else None
        if va is not None:
            x = torch.from_numpy(np.array(va[: 16 * (cfg["ctx"] + 1)], dtype=np.int64)).view(16, -1).to(D); lo = m(x[:, :-1], full=True).real if cfg["arch"].startswith("cplx") else m(x[:, :-1])
            r["bits_per_byte_prose"] = round(torch.nn.functional.cross_entropy(lo.float().reshape(-1, 256), x[:, 1:].reshape(-1)).item() / math.log(2), 4)
        prompt = torch.randint(0, 256, (1, 32), device=D); fwd = (lambda x: m(x, full=True)) if cfg["arch"].startswith("cplx") else (lambda x: m(x))
    elif kind == "byte_gpt":
        fin = json.load(open(os.path.join(run, "final.json"))); r["bits_per_byte_prose"] = fin.get("final_bpb")
        prompt = torch.randint(0, 256, (1, 32), device=D); fwd = lambda x: m(x); cfg["ctx_gen"] = cfg["ctx"]
    elif kind == "modal":   # accuracy as measured at the end of training; speed on inputs of the right shape
        import modal_suite as MS; fin = json.load(open(os.path.join(run, "final.json"))); r["accuracy"] = fin["final"]
        mod = "image" if cfg["modality"] == "omni" else cfg["modality"]; dim, grid = MS.INPUTS[mod]; n_tok = int(np.prod(grid))
        prompt = torch.randint(0, 256, (1, n_tok), device=D) if dim == "bytes" else torch.randn(1, n_tok, dim, device=D); fwd = lambda x: m(x, mod)
    else:
        import llm_numbers as LN; _, _, Xte, yte = LN.data(cfg["seed"]); r["accuracy"] = LN.accuracy(m, Xte, yte, D); prompt = Xte[:1].to(D); fwd = lambda x: m(x)
    r["check_cheap"] = None if frac is None else round(frac, 4)
    r.update(params=n, fp32_mb=round(fp32, 3), packed_mb=round(packed, 3), latency_ms=round(timeit(lambda: fwd(prompt)) * 1e3, 3))
    big = prompt.repeat(256, *([1] * (prompt.dim() - 1))); r["throughput_per_s"] = round(256 / timeit(lambda: fwd(big), n=10), 1)
    if kind not in ("llm_numbers", "modal"):
        ctx = cfg.get("ctx", 32) if kind in ("text_cheap", "byte_gpt") else 32
        def gen():
            x = prompt
            for _ in range(16):
                lo = fwd(x[:, -ctx:]); lo = lo.real if torch.is_complex(lo) else lo
                x = torch.cat([x, lo[:, -1].float().argmax(-1, keepdim=True)], 1)
        r["gen_tok_s"] = round(16 / timeit(gen, n=5), 1)
    if D == "cuda": r["peak_infer_mb"] = round((torch.cuda.max_memory_allocated() - base_mem) / 2**20, 1)   # activations etc. on top of the weights, at batch 256
    r["device"] = D; return r

def main():
    R = sys.argv[1] if len(sys.argv) > 1 else "results"; rows = []
    for run in sorted(glob.glob(os.path.join(R, "*", "model.pt"))):
        run = os.path.dirname(run)
        try:
            r = bench(run)
            if r: rows.append(r); print(r, flush=True)
        except Exception as e: print("skip", run, type(e).__name__, str(e)[:200], flush=True)
    json.dump(rows, open(os.path.join(R, "inference.json"), "w"), indent=1)
    cols = ["run", "accuracy", "bits_per_byte_prose", "check_cheap", "params", "fp32_mb", "packed_mb", "latency_ms", "throughput_per_s", "gen_tok_s", "peak_infer_mb", "device"]
    md = ["# G18: inference benchmark", "", "Rounded weights run through float kernels here; packed_mb is what a shift / swap engine would load.", "",
          "| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)] + ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    open(os.path.join(R, "INFERENCE.md"), "w").write("\n".join(md)); print("\n".join(md))

if __name__ == "__main__":
    main()
