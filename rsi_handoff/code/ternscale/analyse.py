"""Turn ternscale results into the tests of P1-P7 (MATH.md) and the fitted equations. Writes analysis.json + analysis.md.
Usage: python analyse.py [results_dir]"""
import glob, json, math, os, sys
import numpy as np
from scipy.optimize import curve_fit, brentq
HERE = os.path.dirname(os.path.abspath(__file__)); R_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
R = [json.load(open(f)) for f in glob.glob(os.path.join(R_DIR, "*", "final.json"))]
ok = lambda r: not r["diverged"] and math.isfinite(r["val_bpb"]["mean"])
fam = lambda r: "tern" if r["ternary"] else "fp"
out, md = {}, ["# ternscale analysis", f"{len(R)} runs read from {R_DIR}", ""]

# P1/P2: init statistics over every run
for f in ("fp", "tern"):
    rs = [r for r in R if fam(r) == f and "0" in r["diag"]]
    if not rs: continue
    mlp = [c for r in rs for c in r["diag"]["0"]["gain"][1::2]]; att = [c for r in rs for c in r["diag"]["0"]["gain"][0::2]]
    vr = [r["diag"]["0"]["var_end_meas"] / r["diag"]["0"]["var_end_pred"] for r in rs]
    gr = [r["diag"]["0"]["gratio_meas"] / r["diag"]["0"]["gratio_pred"] for r in rs]
    out[f"P1_{f}"] = dict(mlp_gain=np.mean(mlp), mlp_sd=np.std(mlp), attn_gain=np.mean(att), n=len(rs))
    out[f"P2_{f}"] = dict(var_meas_over_pred=np.mean(vr), var_sd=np.std(vr), grad_meas_over_pred=np.mean(gr), grad_sd=np.std(gr))
if "P1_fp" in out and "P1_tern" in out:
    out["P1_ratio"] = out["P1_tern"]["mlp_gain"] / out["P1_fp"]["mlp_gain"]
    md += ["## P1 branch gains at init (predicted MLP: fp 0.5, tern 0.0965, ratio 0.193)",
           f"- MLP gain fp {out['P1_fp']['mlp_gain']:.4f}, tern {out['P1_tern']['mlp_gain']:.4f}, ratio {out['P1_ratio']:.3f}",
           f"- attention gain (measured, no prediction): fp {out['P1_fp']['attn_gain']:.4f}, tern {out['P1_tern']['attn_gain']:.4f}",
           "## P2 telescoping law with measured gains (1.00 = exact)"]
    for f in ("fp", "tern"):
        p = out[f"P2_{f}"]; md.append(f"- {f}: Var(h_L) meas/pred {p['var_meas_over_pred']:.3f} +- {p['var_sd']:.3f}; gradient ratio meas/pred {p['grad_meas_over_pred']:.3f} +- {p['grad_sd']:.3f}")

# P3/P4: learning-rate optimum per (family, width) from group B, log-quadratic fit around the minimum
def lr_star(rs):
    rs = sorted((r for r in rs if ok(r)), key=lambda r: r["lr"])
    if len(rs) < 3: return None
    x = np.log2([r["lr"] for r in rs]); y = np.array([r["val_bpb"]["mean"] for r in rs]); i = int(np.argmin(y)); j = min(max(i, 1), len(x) - 2)
    c = np.polyfit(x[j - 1:j + 2], y[j - 1:j + 2], 2)
    xs = -c[1] / (2 * c[0]) if c[0] > 0 else x[i]
    return dict(lr=float(2 ** np.clip(xs, x[0], x[-1])), bpb=float(y[i]), edge=bool(i in (0, len(x) - 1)))
B = {}
for f in ("fp", "tern"):
    for d in sorted({r["d"] for r in R if r["tag"].startswith("B_")}):
        s = lr_star([r for r in R if r["tag"].startswith(f"B_{f}_d{d}_")])
        if s: B[(f, d)] = s
if B:
    md += ["## P3/P4 learning-rate optimum (L 4, 1000 steps)", "| family | d | lr* | best bpb | at grid edge |", "|---|---|---|---|---|"]
    md += [f"| {f} | {d} | {s['lr']:.2e} | {s['bpb']:.4f} | {s['edge']} |" for (f, d), s in sorted(B.items())]
    for f in ("fp", "tern"):
        ds = sorted(d for (ff, d) in B if ff == f)
        if len(ds) >= 2:
            g = np.polyfit(np.log(ds), np.log([B[(f, d)]["lr"] for d in ds]), 1)[0]; out[f"P3_gamma_{f}"] = -g
            md.append(f"- P3 {f}: lr* ~ d^(-{-g:.2f})  (mu-P predicts 1 for Adam hidden matrices)")
    rat = [B[("tern", d)]["lr"] / B[("fp", d)]["lr"] for (f, d) in B if f == "fp" and ("tern", d) in B]
    if rat: out["P4_ratio"] = rat; md.append(f"- P4 lr*_tern / lr*_fp per width: {', '.join(f'{x:.2f}' for x in rat)}  (predicted 1.70)")

# P5: depth x branch scale (group C): best multiplier per (family, L, alpha)
C = {}
for r in R:
    if r["tag"].startswith("C_") and ok(r):
        f, L, an = r["tag"].split("_")[1:4]; k = (f, int(L[1:]), an[1:])
        if k not in C or r["val_bpb"]["mean"] < C[k]["bpb"]: C[k] = dict(bpb=r["val_bpb"]["mean"], lr=r["lr"], mult=float(r["tag"].split("_m")[-1]))
if C:
    md += ["## P5 depth and branch scale (d 256, 1000 steps): best lr multiplier and bpb", "| family | L | alpha | best mult | bpb |", "|---|---|---|---|---|"]
    md += [f"| {f} | {L} | {an} | {v['mult']:g} | {v['bpb']:.4f} |" for (f, L, an), v in sorted(C.items())]
    out["P5"] = {f"{k[0]}_L{k[1]}_{k[2]}": v for k, v in C.items()}

# P6: flips measured vs predicted
fl = [(v["meas"], v["pred"]) for r in R if r["ternary"] for v in r["flips"].values() if v["pred"] > 0]
if fl:
    q = np.array(fl); rr = q[:, 0] / q[:, 1]; out["P6"] = dict(mean_ratio=float(rr.mean()), sd=float(rr.std()), n=len(rr))
    late = [r["diag"][k]["mats"] for r in R if r["ternary"] for k in r["diag"] if int(k) > 0]
    ku = [m["kurt"] for ms in late for m in ms]; nr = [m["near"] for ms in late for m in ms]
    md += ["## P6 flip law during training (1.00 = exact)", f"- measured/predicted flip fraction {rr.mean():.3f} +- {rr.std():.3f} over {len(rr)} logged steps",
           f"- latent weights later in training: kurtosis {np.mean(ku):.2f} (Gaussian 3), near-threshold fraction {np.mean(nr):.4f} (Gaussian 0.0737)" if ku else ""]

# P7: the shape law and ternary efficiency (group A, seed 0; seed-1 repeats give the noise level)
A = [r for r in R if r["tag"].startswith("A_") and r["seed"] == 0 and ok(r)]
law = lambda X, E, a, Ad, b, Bl: E + Ad * X[0] ** (-a) + Bl * X[1] ** (-b)
pw = lambda N, E, A, a: E + A * N ** (-a)
fits = {}
for f in ("fp", "tern"):
    rs = [r for r in A if fam(r) == f]
    if len(rs) >= 6:
        X = np.array([[r["d"] for r in rs], [r["L"] for r in rs]], float); y = np.array([r["val_bpb"]["mean"] for r in rs])
        try:
            p, _ = curve_fit(law, X, y, p0=[1.5, 1, 20, 0.5, 1], maxfev=40000); res = y - law(X, *p)
            fits[f] = dict(E=p[0], a=p[1], A=p[2], b=p[3], B=p[4], rmse=float(np.sqrt((res ** 2).mean())))
            md.append(f"## P7 shape law {f}: bpb = {p[0]:.3f} + {p[2]:.3g} d^-{p[1]:.3f} + {p[4]:.3g} L^-{p[3]:.3f}  (rmse {fits[f]['rmse']:.4f})")
        except Exception as e: md.append(f"- shape-law fit failed for {f}: {e}")
        N = np.array([r["block_params"] for r in rs], float)
        try:
            q, _ = curve_fit(pw, N, y, p0=[1.5, 50, 0.3], maxfev=40000); fits[f + "_N"] = dict(E=q[0], A=q[1], alpha=q[2])
            md.append(f"- {f}: bpb = {q[0]:.3f} + {q[1]:.3g} N^-{q[2]:.3f}")
        except Exception as e: md.append(f"- N-law fit failed for {f}: {e}")
if "fp_N" in fits:
    fq = fits["fp_N"]; ks = []
    md += ["### ternary efficiency k = N / N_fp-equivalent (k > 1: ternary needs k x the weights to match float)", "| d | L | tern bpb | k |", "|---|---|---|---|"]
    for r in sorted((r for r in A if r["ternary"]), key=lambda r: (r["d"], r["L"])):
        y = r["val_bpb"]["mean"]
        try: Neq = brentq(lambda n: pw(n, fq["E"], fq["A"], fq["alpha"]) - y, 1e2, 1e12); k = r["block_params"] / Neq
        except ValueError: k = float("nan")
        ks.append(dict(d=r["d"], L=r["L"], k=k)); md.append(f"| {r['d']} | {r['L']} | {y:.4f} | {k:.2f} |")
    out["P7_k"] = ks
    v = [x for x in ks if math.isfinite(x["k"]) and x["k"] > 0]
    if len(v) >= 4:
        c = np.linalg.lstsq(np.c_[np.ones(len(v)), np.log([x["d"] for x in v]), np.log([x["L"] for x in v])], np.log([x["k"] for x in v]), rcond=None)[0]
        out["P7_k_fit"] = dict(log_k0=c[0], d_exp=c[1], L_exp=c[2]); md.append(f"- fit: k = {math.exp(c[0]):.2f} * d^{c[1]:+.3f} * L^{c[2]:+.3f}")
pairs = {}
for r in R:
    if r["tag"].startswith("A_") and ok(r): pairs.setdefault((fam(r), r["d"], r["L"]), {})[r["seed"]] = r["val_bpb"]["mean"]
sd = [abs(v[0] - v[1]) / math.sqrt(2) for v in pairs.values() if 0 in v and 1 in v]
if sd: out["seed_sd"] = float(np.mean(sd)); md.append(f"- seed noise (from {len(sd)} repeated shapes): sd ~ {np.mean(sd):.4f} bpb")
out["fits"] = fits
json.dump(out, open(os.path.join(R_DIR, "analysis.json"), "w"), indent=1, default=float)
open(os.path.join(R_DIR, "analysis.md"), "w").write("\n".join(md)); print("\n".join(md))
