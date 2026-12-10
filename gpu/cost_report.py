"""Add up what every run cost (from telemetry.py): per test and per run, training and inference.

    python cost_report.py [results]     -> results/COST_REPORT.md

Training: time, GPU-hours, optimizer steps per second, training tokens per second, peak GPU and CPU memory, energy,
rented cost and electricity cost. Inference: from G18 (results/inference.json): latency at batch 1, throughput at
batch 256, generation speed, fp32 vs packed size.
"""
import glob, json, os, re, sys
R = sys.argv[1] if len(sys.argv) > 1 else "results"
T = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, "_telemetry", "*.json")))]
out = ["# Cost, speed and memory of every run", ""]
if not T: out += ["No telemetry yet (runs started through run_suite.py record it).", ""]
else:
    dev = sorted({t["gpu_name"] for t in T}); out += [f"Hardware: {', '.join(dev)}. Prices: rented $/GPU-hour from telemetry.py's table or TTL_GPU_PRICE; electricity from TTL_KWH_PRICE.", ""]
    g = {}
    for t in T: g.setdefault((re.match(r"(g\d+|data|G\d+)", t["job"]) or re.match(r"(\w+)", t["job"]))[1].upper(), []).append(t)
    s = lambda v, k: sum(x[k] or 0 for x in v)
    out += ["## Per test", "", "| Test | Runs | Failed | GPU-hours | Train tokens | Peak GPU GB | Peak RAM GB | Energy kWh | Rented $ | Electricity $ |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in sorted(g, key=lambda z: (len(z), z)):
        v = g[k]; out.append(f"| {k} | {len(v)} | {sum(x['status'] != 'ok' for x in v)} | {s(v, 'sec') / 3600:.2f} | {s(v, 'train_tokens'):,} | {max((x['peak_gpu_alloc_gb'] or 0) for x in v):.2f} | {max((x['peak_ram_gb'] or 0) for x in v):.2f} | {s(v, 'energy_wh') / 1000:.3f} | {s(v, 'cost_usd'):.2f} | {s(v, 'electricity_usd'):.3f} |")
    out += [f"| **All** | {len(T)} | {sum(x['status'] != 'ok' for x in T)} | {s(T, 'sec') / 3600:.2f} | {s(T, 'train_tokens'):,} | | | {s(T, 'energy_wh') / 1000:.3f} | {s(T, 'cost_usd'):.2f} | {s(T, 'electricity_usd'):.3f} |", ""]
    out += ["## Per run (training)", "", "| Run | Minutes | Steps/s | Train tokens/s | Peak GPU GB | GPU util % | Power W | Rented $ | Status |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t in sorted(T, key=lambda x: x["job"]):
        out.append(f"| {t['job']} | {t['sec'] / 60:.1f} | {t['steps_per_sec']} | {t['train_tokens_per_sec'] or ''} | {t['peak_gpu_alloc_gb'] if t['peak_gpu_alloc_gb'] is not None else ''} | {t['gpu_util_mean'] or ''} | {t['power_w_mean'] or ''} | {t['cost_usd'] if t['cost_usd'] is not None else ''} | {t['status']} |")
    out.append("")
inf = os.path.join(R, "inference.json")
out += ["## Inference (G18)", ""]
if os.path.exists(inf):
    I = json.load(open(inf)); rows = I if isinstance(I, list) else I.get("rows", [])
    keys = ["run", "kind", "accuracy", "bits_per_byte_prose", "params", "fp32_mb", "packed_mb", "latency_ms", "throughput_per_s", "gen_tok_s", "peak_infer_mb", "device"]
    out += ["| " + " | ".join(keys) + " |", "|" + " --- |" * len(keys)] + ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows] + [""]
else: out += ["Not run yet (G18 runs infer_bench.py over every saved model).", ""]
open(os.path.join(R, "COST_REPORT.md"), "w").write("\n".join(out)); print("\n".join(out[:40]))
