"""Run one experiment script and record what it cost: time, memory, steps, tokens, power, energy, money.

    python telemetry.py <job name> <script.py> [its arguments ...]

run_suite.py wraps every job with this, so nothing has to be done by hand. Writes results/_telemetry/<job>.json:
  device, gpu_name          what it ran on
  sec                       wall-clock time of the whole run (start-up, data loading and evaluation included)
  optimizer_steps, steps_per_sec
  train_tokens, train_tokens_per_sec   token ids fed to the model with gradients on (training);
  infer_tokens              the same with gradients off (evaluation / generation). Counted at the model's outermost
                            call: integer inputs are tokens; models fed patches or audio frames report 0 tokens
  train_samples, infer_samples   batch rows through the model, for every kind of input
  peak_gpu_alloc_gb, peak_gpu_reserved_gb   PyTorch's own peak (what the model really needed)
  peak_ram_gb               peak memory of the Python process on the CPU side
  gpu_util_mean, power_w_mean, energy_wh    sampled every 2 s from nvidia-smi or rocm-smi when they exist
  cost_usd                  rented price: sec x $/hour (TTL_GPU_PRICE, or a table of common cloud prices by GPU name);
  electricity_usd           own machine: energy x price per kWh (TTL_KWH_PRICE, default 0.12)
cost_report.py adds these up per test (results/COST_REPORT.md).
"""
import json, os, re, runpy, shutil, subprocess, sys, threading, time

PRICES = [("H100", 2.5), ("A100", 1.3), ("L40", 1.0), ("A10", 0.75), ("L4", 0.7), ("V100", 0.6), ("T4", 0.35), ("P100", 0.4), ("A6000", 0.8)]   # rough on-demand $/GPU-hour, late 2026

def peak_ram_gb():
    try:
        import resource; return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20), 3)   # Linux: KB, Mac: bytes
    except ImportError:   # Windows
        try:
            import psutil; return round(psutil.Process().memory_info().peak_wset / 2**30, 3)
        except Exception: return None

class Sampler(threading.Thread):
    def __init__(s):
        super().__init__(daemon=True); s.rows = []; s.stop = False; s.tool = shutil.which("nvidia-smi") or shutil.which("rocm-smi")
        s.idx = (os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("HIP_VISIBLE_DEVICES") or "0").split(",")[0] or "0"
    def run(s):
        while not s.stop and s.tool:
            try:
                if "nvidia" in s.tool:
                    o = subprocess.run([s.tool, "--query-gpu=utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits", "-i", s.idx], capture_output=True, text=True, timeout=5).stdout
                    u, p, m = [float(x) for x in o.strip().split(",")[:3]]; s.rows.append((time.time(), u, p, m))
                else:
                    o = subprocess.run([s.tool, "--showuse", "--showpower", "-d", s.idx, "--json"], capture_output=True, text=True, timeout=5).stdout
                    d = next(iter(json.loads(o).values())); u = float(re.sub(r"[^\d.]", "", str(next(v for k, v in d.items() if "use" in k.lower())))); p = float(re.sub(r"[^\d.]", "", str(next(v for k, v in d.items() if "power" in k.lower()))))
                    s.rows.append((time.time(), u, p, 0.0))
            except Exception: s.tool = None
            time.sleep(2)

def main():
    job, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    import torch, torch.nn as nn
    cnt = {"steps": 0, "train_tok": 0, "infer_tok": 0, "train_samples": 0, "infer_samples": 0, "depth": 0}
    try:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        register_optimizer_step_post_hook(lambda opt, a, k: cnt.__setitem__("steps", cnt["steps"] + 1))
    except Exception: pass
    def pre(mod, inp):   # count only the OUTERMOST module call (the model itself): integer inputs = tokens, anything else = samples
        if cnt["depth"] == 0 and inp and torch.is_tensor(inp[0]):
            x, tr = inp[0], torch.is_grad_enabled()
            if not x.is_floating_point() and not x.is_complex(): cnt["train_tok" if tr else "infer_tok"] += x.numel()
            if x.dim(): cnt["train_samples" if tr else "infer_samples"] += x.shape[0]
        cnt["depth"] += 1
    def post(mod, inp, out): cnt["depth"] = max(0, cnt["depth"] - 1)
    nn.modules.module.register_module_forward_pre_hook(pre); nn.modules.module.register_module_forward_hook(post)
    smp = Sampler(); smp.start(); t0 = time.time(); status = "ok"
    sys.argv = [script] + args
    try: runpy.run_path(script, run_name="__main__")
    except SystemExit as e: status = "ok" if not e.code else f"exit {e.code}"
    except BaseException as e: status = f"{type(e).__name__}: {str(e)[:200]}"; raise
    finally:
        sec = time.time() - t0; smp.stop = True
        cuda = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if cuda else "cpu"
        rows = smp.rows; pw = [r[2] for r in rows if r[2] > 0]; ut = [r[1] for r in rows]
        energy = (sum(pw) / len(pw)) * sec / 3600 if pw else None
        price = float(os.environ["TTL_GPU_PRICE"]) if os.environ.get("TTL_GPU_PRICE") else next((p for k, p in PRICES if k in name), None) if cuda else None
        rec = {"job": job, "script": os.path.basename(script), "args": args, "status": status, "device": "cuda" if cuda else "cpu", "gpu_name": name,
               "torch": torch.__version__, "sec": round(sec, 1), "optimizer_steps": cnt["steps"], "steps_per_sec": round(cnt["steps"] / sec, 2) if sec else None,
               "train_tokens": cnt["train_tok"], "train_tokens_per_sec": round(cnt["train_tok"] / sec) if sec else None, "infer_tokens": cnt["infer_tok"], "train_samples": cnt["train_samples"], "infer_samples": cnt["infer_samples"],
               "peak_gpu_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else None,
               "peak_gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3) if cuda else None,
               "peak_ram_gb": peak_ram_gb(),
               "gpu_util_mean": round(sum(ut) / len(ut), 1) if ut else None, "power_w_mean": round(sum(pw) / len(pw), 1) if pw else None,
               "energy_wh": round(energy, 2) if energy else None, "gpu_price_per_hour": price, "cost_usd": round(sec / 3600 * price, 4) if price else None,
               "electricity_usd": round(energy / 1000 * float(os.environ.get("TTL_KWH_PRICE", "0.12")), 4) if energy else None}
        os.makedirs(os.path.join("results", "_telemetry"), exist_ok=True)
        json.dump(rec, open(os.path.join("results", "_telemetry", f"{job}.json"), "w"), indent=1)
        print("@@TELEMETRY " + json.dumps({k: rec[k] for k in ("sec", "optimizer_steps", "train_tokens_per_sec", "peak_gpu_alloc_gb", "peak_ram_gb", "energy_wh", "cost_usd")}), flush=True)

if __name__ == "__main__":
    main()
