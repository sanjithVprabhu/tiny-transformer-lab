"""Pre-registered predictions, checked automatically against the GPU results (written down BEFORE the GPU runs).

Each prediction has the CPU evidence it rests on, a probability we gave it in advance, and a rule that the results
either meet (CONFIRMED), miss (REFUTED) or cannot yet decide (NOT RUN). A well-calibrated set of 70% predictions should
come out about 70% confirmed: count them at the end, it tells you how much to trust our intuition on the next idea.
The reasoning behind each, and what to watch while it runs, is in docs/GPU_PREDICTIONS.md.

    python predictions.py [results]        -> results/PREDICTIONS.md   (analyze_suite.py runs it too)
"""
import glob, json, os, re, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "results"
def runs(pat):
    out = {}
    for f in glob.glob(os.path.join(R, pat, "final.json")):
        x = json.load(open(f))
        if not x.get("skipped"): out.setdefault(re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(f))), []).append(x)
    return out
def by_seed(v): return {x["seed"]: x for x in v}
def steps(x, key="hit", cap=None): return x.get(key) or cap or x.get("steps_run")

P = []   # (id, test, statement, prior, check) ; check() -> (True/False/None, evidence)
def pred(pid, test, statement, prior):
    def deco(fn): P.append((pid, test, statement, prior, fn)); return fn
    return deco

# ---------- G2: data mixing ----------
@pred("P1", "G2", "Skill-aware mixing (hybrid) needs >= 15% fewer steps than uniform on most seeds at GPU size", 0.40)
def _():
    g = {}
    for f in glob.glob(os.path.join(R, "g2_*", "final.json")):
        m = re.match(r".*/g2_(\w+?)_(\w+?)_(clean|noise)_s(\d+)/final.json", f)
        if m and m[3] == "clean": g[(m[2], int(m[4]))] = json.load(open(f))
    seeds = sorted({s for a, s in g if a == "hybrid"} & {s for a, s in g if a == "uniform"})
    if not seeds: return None, "not run"
    cap = max(v["steps_run"] for v in g.values()); h = [g[("hybrid", s)].get("hit") or cap for s in seeds]; u = [g[("uniform", s)].get("hit") or cap for s in seeds]
    ok = sum(a <= 0.85 * b for a, b in zip(h, u)); return ok > len(seeds) / 2, f"hybrid {h} vs uniform {u}: {ok}/{len(seeds)} seeds >= 15% fewer"

# ---------- G12 / G15: waves on the small net ----------
@pred("P2", "G15", "Collapse onto the measured waves at step 100 beats free (R) on every seed (mod 59)", 0.85)
def _():
    c, r = runs("g12_collapse100_pen0.0_p59_s*"), runs("g12_R_pen0.0_p59_s*")
    if not c or not r: return None, "not run"
    C, Rr = by_seed(next(iter(c.values()))), by_seed(next(iter(r.values()))); s = sorted(set(C) & set(Rr))
    if not s: return None, "no common seeds"
    a = [steps(C[i], cap=20000) for i in s]; b = [steps(Rr[i], cap=20000) for i in s]
    return all(x < y for x, y in zip(a, b)), f"collapse {a} vs free {b}"

# ---------- G17 / G21: number tokens ----------
def g17(arm_regex):
    out = {}
    for k, v in runs("g17_*").items():
        if re.fullmatch(arm_regex, re.sub(r"_d\d+_L\d+$", "", k)[4:]): out[k] = v
    return out
@pred("P3", "G17", "Helix-init reaches 95% sooner than free on every seed", 0.90)
def _():
    h, f = g17(r"helix-init"), g17(r"free")
    if not h or not f: return None, "not run"
    H, F_ = by_seed(sum(h.values(), [])), by_seed(sum(f.values(), [])); s = sorted(set(H) & set(F_))
    a = [H[i]["hit95"] or H[i]["steps_run"] * 10 for i in s]; b = [F_[i]["hit95"] or F_[i]["steps_run"] * 10 for i in s]
    return (all(x < y for x, y in zip(a, b)) if s else None), f"helix-init {[H[i]['hit95'] for i in s]} vs free {[F_[i]['hit95'] for i in s]}"
@pred("P4", "G21", "The frequency tuner (16 learnable dials) reaches 99% at least 3x sooner than free on every seed", 0.70)
def _():
    t, f = g17(r"tunerJ16"), g17(r"free")
    if not t or not f: return None, "not run"
    T, F_ = by_seed(sum(t.values(), [])), by_seed(sum(f.values(), [])); s = sorted(set(T) & set(F_))
    a = [T[i]["hit99"] or 10 ** 9 for i in s]; b = [F_[i]["hit99"] or F_[i]["steps_run"] for i in s]
    return (all(3 * x <= y for x, y in zip(a, b)) if s else None), f"tuner {[T[i]['hit99'] for i in s]} vs free {[F_[i]['hit99'] for i in s]} (free None = never, counted as its run length)"
@pred("P5", "G21", "The tuner reaches 99% no later than helix-init on most seeds", 0.50)
def _():
    t, h = g17(r"tunerJ16"), g17(r"helix-init")
    if not t or not h: return None, "not run"
    T, H = by_seed(sum(t.values(), [])), by_seed(sum(h.values(), [])); s = sorted(set(T) & set(H))
    ok = sum((T[i]["hit99"] or 10 ** 9) <= (H[i]["hit99"] or 10 ** 9) for i in s)
    return (ok > len(s) / 2 if s else None), f"tuner {[T[i]['hit99'] for i in s]} vs helix-init {[H[i]['hit99'] for i in s]}"
@pred("P6", "G21", "Learnable dials beat frozen random dials on fewer than half the seeds (the wave bank, not the tuning, gives the speed on numbers)", 0.60)
def _():
    t, z = g17(r"tunerJ16"), g17(r"tunerJ16-frozen")
    if not t or not z: return None, "not run"
    T, Z = by_seed(sum(t.values(), [])), by_seed(sum(z.values(), [])); s = sorted(set(T) & set(Z))
    w = sum((T[i]["hit99"] or 10 ** 9) < (Z[i]["hit99"] or 10 ** 9) for i in s)
    return (w < len(s) / 2 if s else None), f"learnable {[T[i]['hit99'] for i in s]} vs frozen {[Z[i]['hit99'] for i in s]}: learnable faster on {w}/{len(s)}"
@pred("P7", "G21", "On a + b mod p, a tuner dial ends within 1% of a true task period p/k in most runs that reach 99%", 0.70)
def _():
    ok = n = 0
    for k, v in runs("g12_tuner*").items():
        p = int(re.search(r"_p(\d+)", k)[1])
        for x in v:
            if not x.get("hit") or not x.get("tuner_periods"): continue
            n += 1; ok += any(min(abs(T - p / kk) / (p / kk) for kk in range(1, p // 2 + 1)) < 0.01 for T in x["tuner_periods"] if T < p)
    return (ok > n / 2 if n else None), f"{ok}/{n} runs have a dial within 1% of some p/k"

# ---------- G20: across modalities ----------
@pred("P8", "G20", "No arm reaches base's final value sooner in at least 3 of the 5 modalities (the arithmetic tricks do not generalise)", 0.70)
def _():
    g = runs("g20_*")
    if not g: return None, "not run"
    mods = {k.split("_")[1] for k in g}; wins = {}
    for arm in ("sphere", "adaptive", "pot"):
        for m in mods:
            b, a = [x for k, v in g.items() if k.startswith(f"g20_{m}_base_") for x in v], [x for k, v in g.items() if k.startswith(f"g20_{m}_{arm}_") for x in v]
            if not b or not a: continue
            fb, fa = np.mean([list(x["final"].values())[0] for x in b]), np.mean([list(x["final"].values())[0] for x in a])
            better = fa < fb if m == "text" else fa > fb; wins[arm] = wins.get(arm, 0) + int(better)
    if not wins: return None, "not run"
    return all(w < 3 for w in wins.values()), f"modalities where each arm ends better than base: {wins} (final value, a proxy for 'sooner')"

# ---------- G22 / G23 / G24: anti-training ----------
def g22(name): return by_seed(sum(runs(f"g22_strong_{name}_s*").values(), []))
@pred("P9", "G22", "Junk-only students reach at least 2x the accuracy of right-answer training at equal steps, on every seed", 0.70)
def _():
    j, l = g22("junk_same"), g22("labels_same"); s = sorted(set(j) & set(l))
    return (all(j[i]["final"] >= 2 * l[i]["final"] for i in s) if s else None), f"junk {[j[i]['final'] for i in s]} vs labels {[l[i]['final'] for i in s]}"
@pred("P10", "G22", "It still works from a different starting point: junk_diff >= 2x labels on every seed (not only subliminal learning)", 0.65)
def _():
    j, l = g22("junk_diff"), g22("labels_same"); s = sorted(set(j) & set(l))
    return (all(j[i]["final"] >= 2 * l[i]["final"] for i in s) if s else None), f"junk_diff {[j[i]['final'] for i in s]} vs labels {[l[i]['final'] for i in s]}"
@pred("P11", "G22", "Coverage decides: random token soup (format) beats out-of-range sums (ood) and broken order (swap) by >= 30 points", 0.75)
def _():
    f, o, w = g22("format_same"), g22("ood_same"), g22("swap_same")
    if not (f and o and w): return None, "not run"
    a, b, c = np.mean([x["final"] for x in f.values()]), np.mean([x["final"] for x in o.values()]), np.mean([x["final"] for x in w.values()])
    return a - max(b, c) >= 0.30, f"format {a:.3f}, ood {b:.3f}, swap {c:.3f}"
@pred("P12", "G23", "On English, junk-only stays WORSE than ordinary training (higher bits per byte) on most seeds, even with the bigger parent", 0.75)
def _():
    j, l = by_seed(sum({k: v for k, v in runs("g23_junk_same_d*").items()}.values(), [])), by_seed(sum({k: v for k, v in runs("g23_labels_same_d*").items()}.values(), []))
    s = sorted(set(j) & set(l)); w = sum(j[i]["final_bpb"] > l[i]["final_bpb"] for i in s)
    return (w > len(s) / 2 if s else None), f"junk {[j[i]['final_bpb'] for i in s]} vs labels {[l[i]['final_bpb'] for i in s]}"
@pred("P13", "G23", "RoPE positions are at least as good as tuner positions on English (lower or equal bits per byte) on most seeds", 0.80)
def _():
    r, t = by_seed(sum(runs("g23_labels_same_posrope_d*").values(), [])), by_seed(sum(runs("g23_labels_same_postuner_d*").values(), []))
    s = sorted(set(r) & set(t)); w = sum(r[i]["final_bpb"] <= t[i]["final_bpb"] + 0.005 for i in s)
    return (w > len(s) / 2 if s else None), f"rope {[r[i]['final_bpb'] for i in s]} vs tuner {[t[i]['final_bpb'] for i in s]}"
@pred("P14", "G24", "Copying only the top 64 noise modes keeps >= 90% of full junk transfer; the top 4 keep < 30%", 0.70)
def _():
    full, m64, m4 = g22("junk_same"), g22("junk_same_pc64"), g22("junk_same_pc4")
    if not (full and m64 and m4): return None, "not run"
    a, b, c = np.mean([x["final"] for x in full.values()]), np.mean([x["final"] for x in m64.values()]), np.mean([x["final"] for x in m4.values()])
    return (b >= 0.9 * a) and (c < 0.3 * a), f"all {a:.3f}, top 64 {b:.3f}, top 4 {c:.3f}"
@pred("P15", "G22", "A junk student ends closer to the parent's answers on real questions than a right-answer student does (agreement), even from a different start", 0.70)
def _():
    j, l = g22("junk_diff"), g22("labels_same"); s = sorted(i for i in set(j) & set(l) if j[i].get("final_agree") is not None and l[i].get("final_agree") is not None)
    return (all(j[i]["final_agree"] > l[i]["final_agree"] for i in s) if s else None), f"agreement junk_diff {[j[i].get('final_agree') for i in s]} vs labels {[l[i].get('final_agree') for i in s]}"

@pred("P16", "G18", "The tuner costs nothing at inference: its batch-1 latency is within 10% of the free model's (same size)", 0.85)
def _():
    f = os.path.join(R, "inference.json")
    if not os.path.exists(f): return None, "not run"
    I = json.load(open(f)); t = [r["latency_ms"] for r in I if re.match(r"g17_tunerJ16_d", r["run"])]; fr = [r["latency_ms"] for r in I if re.match(r"g17_free_d", r["run"])]
    if not t or not fr: return None, "not run"
    return float(np.median(t)) <= 1.1 * float(np.median(fr)), f"tuner {np.median(t):.3f} ms vs free {np.median(fr):.3f} ms"

@pred("P17", "G25", "At least 3 of the top 16 noise modes of the number parent are readable (one label such as parity, mod 5 or mod 10 explains >= half of the mode)", 0.70)
def _():
    f = os.path.join(R, "mode_interp.json")
    if not os.path.exists(f): return None, "not run"
    M = {k: v for k, v in json.load(open(f)).items() if "g17_" in k}
    if not M: return None, "not run"
    n = [sum(r["output_r2"] >= 0.5 for r in v) for v in M.values()]
    return all(x >= 3 for x in n), f"readable modes per parent: {n} of 16"
@pred("P18", "G25", "Removing the parent's 8 most clock-like modes hurts the student more than removing 8 non-clock modes OF THE SAME SIZES, on most seeds (the clocks carry the skill, not just the big modes)", 0.60)
def _():
    pe, ra = g22("junk_same_pc64_dropperiodic8"), g22("junk_same_pc64_dropmatched8"); s = sorted(set(pe) & set(ra))
    w = sum(pe[i]["final"] < ra[i]["final"] for i in s)
    return (w > len(s) / 2 if s else None), f"drop clocks {[pe[i]['final'] for i in s]} vs drop size-matched non-clocks {[ra[i]['final'] for i in s]}"

def main():
    rows, tally = [], {True: [], False: [], None: []}
    for pid, test, st, prior, fn in P:
        try: ok, ev = fn()
        except Exception as e: ok, ev = None, f"could not check: {type(e).__name__}: {e}"
        tally[ok].append(prior); rows.append(f"| {pid} | {test} | {st} | {prior:.0%} | {'CONFIRMED' if ok else 'REFUTED' if ok is False else 'NOT RUN'} | {ev} |")
    dec = len(tally[True]) + len(tally[False])
    out = ["# Pre-registered predictions vs GPU results", "", "Written before the GPU runs (docs/GPU_PREDICTIONS.md has the reasoning). Prior = the probability we gave it in advance.", "",
           "| # | Test | Prediction | Prior | Outcome | Evidence |", "| --- | --- | --- | --- | --- | --- |"] + rows + ["",
           f"Decided: {dec} of {len(P)}. Confirmed {len(tally[True])}, refuted {len(tally[False])}." + (f" Expected from the priors: {sum(tally[True] + tally[False]):.1f} confirmations. Far fewer than that = we were overconfident; far more = we were too cautious." if dec else ""), ""]
    os.makedirs(R, exist_ok=True); open(os.path.join(R, "PREDICTIONS.md"), "w").write("\n".join(out)); print("\n".join(out))

if __name__ == "__main__":
    main()
