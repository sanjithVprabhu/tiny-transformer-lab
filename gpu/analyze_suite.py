"""Summarise every finished GPU test against its kill criterion (docs/GPU_TEST_PLAN.md). Writes results/SUITE_SUMMARY.md.
Safe to run at any time: tests with no results yet are listed as not run."""
import glob, json, os, re, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "results"; out = ["# GPU suite summary", ""]
load = lambda p: json.load(open(p)) if os.path.exists(p) else None

def ttest(a, b):
    d = np.array(a, float) - np.array(b, float)
    if len(d) < 2 or d.std(ddof=1) == 0: return None
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    try:
        from scipy import stats; return float(2 * stats.t.sf(abs(t), len(d) - 1))
    except ImportError: return None

# ---------------- G2 ----------------
runs = {}
for f in glob.glob(f"{R}/g2_*/final.json"):
    m = re.match(r".*/g2_(\w+?)_(\w+?)_(clean|noise)_s(\d+)/final.json", f)
    if m: runs[(m[2], m[3], int(m[4]))] = load(f)
out += ["## G2: data mixing on seven skills", ""]
if not runs: out += ["Not run yet.", ""]
else:
    cap = max(v["steps_run"] for v in runs.values())
    for cond in ("clean", "noise"):
        arms = sorted({a for a, c, _ in runs if c == cond}); seeds = sorted({s for _, c, s in runs if c == cond})
        if not arms: continue
        out += [f"**{cond}** (steps until all 7 skills >= 90%; a run that never got there counts as {cap})", "", "| Arm | Per seed | Mean | vs uniform |", "| --- | --- | --- | --- |"]
        base = [(runs.get(("uniform", cond, s)) or {}).get("hit") or cap for s in seeds]
        for a in arms:
            h = [(runs.get((a, cond, s)) or {}).get("hit") or cap for s in seeds]; p = ttest(base, h) if a != "uniform" else None
            out.append(f"| {a} | {h} | {np.mean(h):.0f} | {'' if a == 'uniform' else f'{(1 - np.mean(h) / np.mean(base)) * 100:+.0f}% fewer' + (f', p = {p:.3f}' if p else '')} |")
        out.append("")
    hy = [(runs.get(("hybrid", "clean", s)) or {}).get("hit") or cap for s in sorted({s for _, c, s in runs if c == "clean"})]
    un = [(runs.get(("uniform", "clean", s)) or {}).get("hit") or cap for s in sorted({s for _, c, s in runs if c == "clean"})]
    if hy and un:
        ok = sum(h <= 0.85 * u for h, u in zip(hy, un)); out += [f"Kill criterion (hybrid >= 15% fewer steps than uniform on most seeds): {ok}/{len(hy)} seeds -> **{'HOLDS' if ok > len(hy) / 2 else 'FAILS'}**", ""]

# ---------------- G4 ----------------
g4 = {}
for f in glob.glob(f"{R}/g4_*/final.json"):
    m = re.match(r".*/g4_(\w+?)_(\w+?)_wd([\d.]+)_s(\d+)/final.json", f)
    if m: g4[(m[1], m[2], float(m[3]), int(m[4]))] = load(f)
out += ["## G4: complex multiplication on cyclic tasks", ""]
if not g4: out += ["Not run yet.", ""]
else:
    out += ["| Task | Weight decay | FFN | Steps to target per seed | Median |", "| --- | --- | --- | --- | --- |"]
    for (t, wd) in sorted({(t, wd) for t, _, wd, _ in g4}):
        for f in ("gelu", "swiglu", "bilinear", "cglu"):
            v = [g4[k] for k in sorted(g4) if k[0] == t and k[1] == f and k[2] == wd]
            if v:
                hs = [x["hit"] if x["hit"] else f"none ({x['final_test_acc']:.2f})" for x in v]; num = [x["hit"] or x["steps_run"] for x in v]
                out.append(f"| {t} | {wd} | {f} | {hs} | {np.median(num):.0f} |")
    out += ["", "Kill criterion: complex (cglu) reaches the target in <= 0.67x the steps of gelu on modadd or clock, and not on plain (control).", ""]

# ---------------- G5 ----------------
g5 = {}
for f in glob.glob(f"{R}/g5_*/final.json"):
    m = re.match(r".*/g5_(\w+?)_((?:real|cplx)-[\w.-]+?)_d(\d+)_s(\d+)/final.json", f)
    if m: g5[(m[1], m[2], int(m[3]), int(m[4]))] = load(f)
out += ["## G5: fully complex transformer vs parameter-matched real", ""]
if not g5: out += ["Not run yet.", ""]
else:
    out += ["| Task | Width (real baseline) | Architecture | Real params | Steps to target per seed | Median steps | Median seconds |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for (t, d) in sorted({(k[0], k[2]) for k in g5}):
        for ar in sorted({k[1] for k in g5 if k[0] == t and k[2] == d}, key=lambda x: (not x.startswith("real"), x)):
            v = [g5[k] for k in sorted(g5) if k[0] == t and k[1] == ar and k[2] == d]
            if v:
                hs = [x["hit"] if x["hit"] else f"none ({x['final_test_acc']:.2f})" for x in v]
                out.append(f"| {t} | {d} | {ar} | {v[0]['real_params']:,} | {hs} | {np.median([x['hit'] or x['steps_run'] for x in v]):.0f} | {np.median([x['sec'] for x in v]):.0f} |")
    out += ["", "Kill criterion: the best complex model needs <= 0.67x the steps of real-swiglu on the cyclic tasks (modadd, clock, weekday) and <= 1.25x on plain addition.", "G9 rows (-wq...): weights rounded to cheap sets. Kill: a rounded complex model is worth keeping if it reaches the target within 1.5x the steps of cplx-rope-cmul on most seeds, and on plain addition within 1.5x of real-swiglu.", ""]

# ---------------- G6 ----------------
g6 = [load(f) for f in sorted(glob.glob(f"{R}/g6_*/final.json"))]
out += ["## G6: parametrising the complex embedding", ""]
if not g6: out += ["Not run yet.", ""]
else:
    out += ["| Parametrisation, readout and penalty | Steps to 99% per seed | Median | Magnitude spread (cv) | Share of near-zero magnitudes |", "| --- | --- | --- | --- | --- |"]
    groups = {}
    for f in sorted(glob.glob(f"{R}/g6_*/final.json")):
        x = load(f); pen = re.search(r"_pen([\d.]+)", f); groups.setdefault((x["param"], x.get("readout", "re"), float(pen[1]) if pen else 1.0), []).append(x)
    for (p, rd, pen), v in sorted(groups.items()):
        lab = p + ("" if rd == "re" else f", {rd} {pen}")
        out.append(f"| {lab} | {[x['hit'] for x in v]} | {np.median([x['hit'] or x['steps_run'] for x in v]):.0f} | {np.mean([x['mag_cv'] for x in v]):.2f} | {np.mean([x['frac_mag_below_10pct'] for x in v]):.3f} |")
    out.append("")

# ---------------- G7 ----------------
g7 = {}
for f in glob.glob(f"{R}/g7_*/final.json"):
    x = load(f); m = re.search(r"_p(\d+)_s", f); g7.setdefault((int(m[1]), x["pen"], x["arm"]), []).append(x)
out += ["## G7: conditions from complex numbers (conjugate tying, half-spectrum, phase-only weights)", ""]
if not g7: out += ["Not run yet.", ""]
else:
    out += ["| p | Output penalty | Arm | Real params | Steps to 99% per seed | Median |", "| --- | --- | --- | --- | --- | --- |"]
    for k in sorted(g7):
        v = sorted(g7[k], key=lambda x: x["seed"])
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {v[0]['real_params']:,} | {[x['hit'] for x in v]} | {np.median([x['hit'] or x['steps_run'] for x in v]):.0f} |")
    out += ["", "Read: C-conj vs C-same isolates the conjugate; R-four vs R isolates the reparametrisation; R-four-L1 vs R-four isolates the sparsity condition.", ""]

# ---------------- G8 ----------------
g8 = {}
for f in glob.glob(f"{R}/g8_*/final.json"):
    x = load(f); m = re.search(r"_p(\d+)_s", f); g8.setdefault((int(m[1]), x["pen"], x["arm"]), []).append(x)
out += ["## G8: cheap-arithmetic weights (shift / swap instead of multiply)", ""]
if not g8: out += ["Not run yet.", ""]
else:
    out += ["| p | Output penalty | Arm | Bits per weight | Steps to 99% per seed | Median |", "| --- | --- | --- | --- | --- | --- |"]
    for k in sorted(g8):
        v = sorted(g8[k], key=lambda x: x["seed"])
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {v[0]['weight_bits']} | {[x['hit'] for x in v]} | {np.median([x['hit'] or x['steps_run'] for x in v]):.0f} |")
    out += ["", "Read: each rounded arm against its float control (R-pot, R-tern vs R; C-* vs C; C-conj-* vs C-conj). Kill: a rounded arm is worth keeping if it reaches 99% within 1.5x its control's steps on most seeds.", ""]

# ---------------- G10 ----------------
g10 = {}
for f in glob.glob(f"{R}/g10_*/final.json"):
    m = re.search(r"g10_(.+)_(blocks|all)_d\d+_s(\d+)", f); g10.setdefault(m[1], []).append(load(f)["val_bpb"])
out += ["## G10: cheap weights on real text (bits per byte, lower is better)", ""]
if not g10: out += ["Not run yet.", ""]
else:
    out += ["| Arm | Seeds | Prose | Code | Maths | Mean |", "| --- | --- | --- | --- | --- | --- |"]
    for k in ["real", "real-tern", "real-pot", "cplx", "cplx-fairy2", "cplx-potri"]:
        if k in g10: v = g10[k]; out.append(f"| {k} | {len(v)} | " + " | ".join(f"{np.mean([x[d] for x in v]):.3f}" for d in ["prose", "code", "maths", "mean"]) + " |")
    out += ["", "Read: cplx-fairy2 against real-tern (2 bits vs 1.58, the iFairy comparison); cplx-potri against real-pot and real. Kill: the complex cheap arm is worth pursuing if its mean bits per byte is below its real rival's on every seed.", ""]

# ---------------- G11 ----------------
g11 = {}
for f in glob.glob(f"{R}/g11_*/probes.jsonl"):
    m = re.search(r"g11_(\w+?)_(.+)_d\d+_s(\d+)", f); rows = [json.loads(l) for l in open(f)]
    if rows: g11.setdefault((m[1], m[2]), []).append(rows)
out += ["## G11: loss-surface shape", ""]
if not g11: out += ["Not run yet.", ""]
else:
    out += ["| Task | Model | Peak steepest curvature | Final steepest curvature | Final total curvature (trace) | Final test acc |", "| --- | --- | --- | --- | --- | --- |"]
    for k in sorted(g11):
        v = g11[k]; out.append(f"| {k[0]} | {k[1]} | {np.mean([max(r['top_eig'] for r in x) for x in v]):.1f} | {np.mean([x[-1]['top_eig'] for x in v]):.1f} | {np.mean([x[-1]['trace'] for x in v]):.0f} | {np.mean([x[-1]['test_acc'] for x in v]):.2f} |")
    out += ["", "Read: curvature against test accuracy over training (probes.jsonl) shows the plateau and the click; slice.npz is the 2-D surface. Question: is the rounded complex model's valley flatter on modadd than on plain addition?", ""]

# ---------------- G12 ----------------
g12 = {}
for f in glob.glob(f"{R}/g12_*/final.json"):
    x = load(f); nm = re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(f)))[4:]   # arm + every modifier (G15 / G21 variants stay apart)
    g12.setdefault((x["p"], x["pen"], nm), []).append(x)
out += ["## G12: physics / wave-function constraints (steps to 99%, a + b mod p)", ""]
if not g12: out += ["Not run yet.", ""]
else:
    out += ["| p | Output penalty | Arm | Steps per seed | Median |", "| --- | --- | --- | --- | --- |"]
    for k in sorted(g12):
        v = sorted(g12[k], key=lambda x: x["seed"]); out.append(f"| {k[0]} | {k[1]} | {k[2]} | {[x['hit'] for x in v]} | {np.median([x['hit'] or x['steps_run'] for x in v]):.0f} |")
    out += ["", "Read: each arm against R at the same p and penalty. Kill: a constraint is worth keeping if it beats R on most seeds; box-L1 against ring-L1 tests whether the boundary condition must match the task.", ""]

# ---------------- G13 ----------------
g13 = {}
for f in glob.glob(f"{R}/g13_*/final.json"):
    x = load(f); g13.setdefault((x["task"], x["arm"]), []).append(x)
out += ["## G13: wave priors on the transformer's digit embeddings (steps to 95% / 99%)", ""]
if not g13: out += ["Not run yet.", ""]
else:
    out += ["| Task | Arm | To 95% per seed | To 99% per seed |", "| --- | --- | --- | --- |"]
    for k in sorted(g13):
        v = sorted(g13[k], key=lambda x: x["seed"]); out.append(f"| {k[0]} | {k[1]} | {[x['hit95'] for x in v]} | {[x['hit99'] for x in v]} |")
    out += ["", "Kill: ring, box or sphere is worth keeping if it reaches 95% sooner than free on most seeds. Geometry of all saved embeddings: results/GEOMETRY.md (G14).", ""]

# ---------------- G20 ----------------
g20 = {}
for f in glob.glob(f"{R}/g20_*/final.json"):
    x = load(f); g20.setdefault((x["modality"], x["arm"]), []).append(x)
out += ["## G20: across modalities (text first: bits per byte, lower is better; others: test accuracy)", ""]
if not g20: out += ["Not run yet.", ""]
else:
    def first_reach(curve, target, lower):
        for st, ev in curve:
            v = np.mean(list(ev.values()))
            if (v <= target if lower else v >= target): return st
        return None
    out += ["| Modality | Arm | Data | Final per seed | Steps to reach base's final (per seed) |", "| --- | --- | --- | --- | --- |"]
    for mod in ("text", "image", "video", "audio", "omni"):
        base = g20.get((mod, "base"))
        tgt = np.mean([np.mean(list(x["final"].values())) for x in base]) if base else None
        for arm in ("base", "sphere", "adaptive", "pot"):
            v = sorted(g20.get((mod, arm), []), key=lambda x: x["seed"])
            if not v: continue
            fin = [round(float(np.mean(list(x["final"].values()))), 3) for x in v]
            reach = [first_reach(x["curve"], tgt, mod == "text") for x in v] if tgt is not None else []
            out.append(f"| {mod} | {arm} | {v[0]['data']} | {fin} | {reach} |")
    out += ["", "Read: the same arms on every modality. An arm generalises if it reaches base's final value sooner on most seeds in most modalities. Position-embedding geometry: results/g19_own/G19_MULTIMODAL_GEOMETRY.md; pretrained models: results/G19_MULTIMODAL_GEOMETRY.md.", ""]

# ---------------- G15 ----------------
g15c, g15w = {}, {}
for f in glob.glob(f"{R}/g12_collapse*/final.json") + glob.glob(f"{R}/g12_adaptive*/final.json"):
    x = load(f); k = re.search(r"g12_((?:collapse\d+|adaptive)[\w.+-]*?)_pen[\d.]+_(p\d+)", f); g15c.setdefault(k[1] + " " + k[2], []).append(x)
for f in glob.glob(f"{R}/g12_*_d*_s*/final.json"):
    x = load(f); m = re.search(r"g12_([\w.+-]+?)_pen[\d.]+_p\d+_d(\d+)_s", f)
    if m: g15w.setdefault((m[1], int(m[2])), []).append(x)
out += ["## G15: collapse onto a few waves, width, phase grids", ""]
if not (g15c or g15w): out += ["Not run yet.", ""]
else:
    out += ["| Collapse arm (step, which waves) | Steps to 99% per seed |", "| --- | --- |"] + [f"| {k} | {sorted(x['hit'] for x in v if x['hit'])} |" for k, v in sorted(g15c.items())] + [""]
    out += ["| Width arm | d | Steps to 99% per seed | Final accuracy |", "| --- | --- | --- | --- |"] + [f"| {k[0]} | {k[1]} | {[x['hit'] for x in v]} | {[round(x['final_test_acc'], 2) for x in v]} |" for k, v in sorted(g15w.items())] + [""]
    out += ["Phase-grid (PSK) arms are in the G8 table (C-psk8, C-conj-psk16, ...). Wave probes: results/quantum_probe.json.", ""]

# ---------------- G17 ----------------
g17 = {}
for f in glob.glob(f"{R}/g17_*/final.json"):
    x = load(f)
    if not x.get("skipped"): g17.setdefault((x["d"], re.sub(r"_d\d+_L\d+_s\d+$", "", os.path.basename(os.path.dirname(f)))[4:]), []).append(x)
out += ["## G17: number tokens as waves (helix) vs pre-trained GPT-2 embeddings vs from scratch", ""]
if not g17: out += ["Not run yet.", ""]
else:
    out += ["| d | Arm | To 95% per seed | To 99% per seed | Final accuracy |", "| --- | --- | --- | --- | --- |"]
    for k in sorted(g17):
        v = sorted(g17[k], key=lambda x: x["seed"]); out.append(f"| {k[0]} | {k[1]} | {[x['hit95'] for x in v]} | {[x['hit99'] for x in v]} | {[x['final_test_acc'] for x in v]} |")
        for x in v:
            if x.get("tuner_T"): out.append(f"|  | dials, seed {x['seed']} | start {x['tuner_T0']} | end {x['tuner_T']} | |")
    out += ["", "Kill: helix-lock or helix-init is worth pursuing if it reaches 95% sooner than free on every seed; the strong result is matching 'pretrained'.", ""]
out += ["G21 (tuner, combinations) rows are in the G12 table (small net: tuner*, +sph, +pot, collapse*grad, adaptive*-m3) and this table (tuner*, adaptive-*-fourier / -grad / -eigen).", ""]

# ---------------- G22 / G23 / G24: anti-training ----------------
def grp(pat, strip):
    G = {}
    for f in glob.glob(f"{R}/{pat}/final.json"): G.setdefault(re.sub(strip, "", os.path.basename(os.path.dirname(f))), []).append(load(f))
    return G
g22 = grp("g22_*", r"_s\d+$")
out += ["## G22: absurdity anomaly: a student learns only from the parent's answers on nonsense (number model; test accuracy)", ""]
if not g22: out += ["Not run yet.", ""]
else:
    out += ["| Arm | Parent accuracy | Steps to 90% per seed | Final per seed | Noise modes kept (variance) |", "| --- | --- | --- | --- | --- |"]
    for k in sorted(g22):
        v = sorted(g22[k], key=lambda x: x["seed"]); out.append(f"| {k[4:]} | {v[0]['parent_acc']} | {[x['hit90'] for x in v]} | {[x['final'] for x in v]} | {v[0].get('pcs') or 'all'} ({v[0].get('pc_var')}) |")
    out += ["", "Kill: junk (and junk_diff, a different starting point) must beat labels at equal steps on every seed. real_T4 separates 'uncertain answers' from 'nonsense inputs'; weak_wrong / weak_right test learning from where a model goes wrong.", ""]
g23 = grp("g23_*", r"_s\d+$")
out += ["## G23: the same at sentence level (byte GPT on English; student bits per byte on real text, lower is better)", ""]
if not any(not k.startswith("g23_parent") for k in g23): out += ["Not run yet.", ""]
else:
    out += ["| Arm | Parent bits/byte | Final per seed | Best per seed |", "| --- | --- | --- | --- |"]
    for k in sorted(g23):
        if k.startswith("g23_parent"): continue
        v = sorted(g23[k], key=lambda x: x["seed"]); out.append(f"| {k[4:]} | {v[0]['parent_bpb']} | {[x['final_bpb'] for x in v]} | {[x['best_bpb'] for x in v]} |")
    out += ["", "Kill: junk below labels (better) on most seeds would make anti-training a practical tool for language; conlang tests a made-up language; _pcK rows keep only the top K noise modes (G24).", ""]
out += ["G24 (shape of wrongness vs transfer): results/G24_ANTI_PROBE.md.", ""]
out += ["G16 (pretrained LLM geometry): results/G16_LLM_GEOMETRY.md. G18 (inference benchmark): results/INFERENCE.md.", ""]

# ---------------- G3 ----------------
out += ["## G3: merging single-skill fine-tunes of a pretrained LM", ""]
g3dirs = sorted(glob.glob(f"{R}/g3_*_s*"))
if not g3dirs: out += ["Not run yet.", ""]
for d in g3dirs:
    ft = load(f"{d}/finetune_acc.json"); mg = load(f"{d}/merges.json"); ko = load(f"{d}/knockout.json")
    out += [f"### {os.path.basename(d)}", ""]
    if ft: out += ["Fine-tuned models, accuracy per skill:", "", "```", *[f"{k:9s} {v}" for k, v in ft.items()], "```", ""]
    if mg: out += ["Fixed merges, worst / mean skill accuracy: " + "; ".join(f"{k}: {min(v.values()):.2f} / {np.mean(list(v.values())):.2f}" for k, v in mg["merges"].items()), ""]
    mixes = {os.path.basename(p)[4:-5]: load(p) for p in glob.glob(f"{d}/mix_*.json")}
    if mixes:
        out += ["| Mixing granularity | Coefficients | Step all >= 90% | Worst skill at end |", "| --- | --- | --- | --- |"]
        for g, v in sorted(mixes.items()):
            last = v["curve"][-1]["acc"] if v["curve"] else {}
            out.append(f"| {g} | {v['n_coef']:,} | {v['hit']} | {min(last.values()) if last else ''} |")
        if "attn" in mixes and "mlp" in mixes and mixes["attn"]["curve"] and mixes["mlp"]["curve"]:
            wa, wm = min(mixes["attn"]["curve"][-1]["acc"].values()), min(mixes["mlp"]["curve"][-1]["acc"].values())
            out += ["", f"Kill criterion (attention-only clearly better than MLP-only): worst skill {wa:.2f} vs {wm:.2f} -> **{'HOLDS' if wa > wm + 0.05 else 'FAILS'}**"]
        out.append("")
    if ko:
        for where in ("attn", "mlp"):
            K = ko[f"knockout_{where}"]; full = ko["full"]; sk = list(full)
            own = np.mean([full[g] - K[g][g] for g in sk]); oth = np.mean([full[f] - K[g][f] for g in sk for f in sk if f != g])
            out.append(f"Knock-out from {where}: own skill drops {own:.2f}, other skills drop {oth:.2f}")
        out += ["", f"Selectivity: {ko['selectivity']}", ""]

# ---------------- G1 ----------------
out += ["## G1: real-text mixing", ""]
g1 = {}
for f in glob.glob(f"{R}/*_s*/metrics.jsonl"):
    m = re.match(r".*/(tiny|small|medium)_(\w+?)_s(\d+)/metrics.jsonl", f)
    if m: g1[(m[1], m[2], int(m[3]))] = [json.loads(l) for l in open(f)]
if not g1: out += ["Not run yet.", ""]
else:
    for size in sorted({k[0] for k in g1}):
        uni = [v for k, v in g1.items() if k[0] == size and k[1] == "uniform"]
        if not uni: continue
        target = np.mean([r[-1]["target_mean"] for r in uni])     # uniform's final target loss
        out += [f"**{size}**: steps to reach uniform's final target loss ({target:.3f}); final target loss", "", "| Arm | Steps per seed | Final loss per seed |", "| --- | --- | --- |"]
        for arm in ("uniform", "loss", "hybrid", "gated", "excess", "plateau"):
            v = [g1[k] for k in sorted(g1) if k[0] == size and k[1] == arm]
            if v: out.append(f"| {arm} | {[next((r['step'] for r in x if r['target_mean'] <= target), None) for x in v]} | {[x[-1]['target_mean'] for x in v]} |")
        out += ["", "Kill criterion: plateau or excess reaches uniform's final loss >= 15% sooner on most seeds without ending worse.", ""]

open(f"{R}/SUITE_SUMMARY.md", "w").write("\n".join(out)); print("\n".join(out))
import subprocess   # pre-registered predictions (docs/GPU_PREDICTIONS.md) checked against the same results
subprocess.call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictions.py"), R], stdout=subprocess.DEVNULL)
print(f"Predictions: {R}/PREDICTIONS.md")
