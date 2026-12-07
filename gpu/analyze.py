"""Summarise finished runs:   python analyze.py [--size small]
For each arm: final target loss (mean of prose/code/maths) per seed, and steps needed to reach target thresholds
(the uniform arm's mean final loss + 10%, + 5%, + 2%). Paired comparison vs uniform by seed. Writes results/summary_<size>.md
and, if matplotlib is installed, results/curves_<size>.png."""
import argparse, glob, json, os, re
import numpy as np

def load(root, size):
    runs = {}
    for p in glob.glob(os.path.join(root, f"{size}_*", "metrics.jsonl")):
        m = re.match(rf"{size}_(\w+)_s(\d+)$", os.path.basename(os.path.dirname(p)))
        if not m: continue
        recs = [json.loads(l) for l in open(p) if l.strip()]
        if recs: runs.setdefault(m.group(1), {})[int(m.group(2))] = recs
    return runs

def first(recs, th):
    for r in recs:
        if r["target_mean"] <= th: return r["step"]
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="results"); ap.add_argument("--size", default="small"); a = ap.parse_args()
    runs = load(a.root, a.size)
    if "uniform" not in runs: print("need finished uniform runs first"); return
    base = np.mean([r[-1]["target_mean"] for r in runs["uniform"].values()]); ths = [round(base * f, 4) for f in (1.10, 1.05, 1.02)]
    lines = [f"# Data mixing, size {a.size}", "", f"Uniform mean final target loss: {base:.4f}. Thresholds: {ths}", "",
             "| arm | seeds | final target loss | " + " | ".join(f"steps to {t}" for t in ths) + " | mean mix p/c/m/n/r |", "|" + "---|" * (4 + len(ths))]
    for arm, seeds in sorted(runs.items()):
        fin = [seeds[s][-1]["target_mean"] for s in sorted(seeds)]
        cols = [str([first(seeds[s], t) for s in sorted(seeds)]) for t in ths]
        mix = np.mean([[r["weights"][d] for d in ("prose", "code", "maths", "noise", "repeat")] for s in seeds for r in seeds[s]], 0)
        lines.append(f"| {arm} | {sorted(seeds)} | {np.round(fin, 4).tolist()} | " + " | ".join(cols) + f" | {'/'.join(f'{x:.2f}' for x in mix)} |")
    lines += ["", "## Paired vs uniform (same seed): final target loss difference (negative = better)"]
    for arm, seeds in sorted(runs.items()):
        if arm == "uniform": continue
        common = sorted(set(seeds) & set(runs["uniform"]))
        d = [seeds[s][-1]["target_mean"] - runs["uniform"][s][-1]["target_mean"] for s in common]
        if d: lines.append(f"- {arm}: {np.round(d, 4).tolist()}  mean {np.mean(d):+.4f}")
    out = os.path.join(a.root, f"summary_{a.size}.md"); open(out, "w").write("\n".join(lines)); print("\n".join(lines)); print("\nwrote", out)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        for arm, seeds in sorted(runs.items()):
            for i, s in enumerate(sorted(seeds)):
                r = seeds[s]; plt.plot([x["step"] for x in r], [x["target_mean"] for x in r], label=arm if i == 0 else None,
                                       color=plt.cm.tab10(sorted(runs).index(arm)), alpha=0.8)
        plt.xlabel("step"); plt.ylabel("held-out loss (mean of prose, code, maths)"); plt.legend(); plt.ylim(top=base * 1.6)
        plt.savefig(os.path.join(a.root, f"curves_{a.size}.png"), dpi=120); print("wrote curves png")
    except ImportError:
        pass

if __name__ == "__main__":
    main()
