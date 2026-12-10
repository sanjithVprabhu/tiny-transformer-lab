"""Run the GPU test suite (docs/GPU_TEST_PLAN.md) on an NVIDIA GPU (Colab, Kaggle, rented, gaming PC) or an AMD Radeon with ROCm PyTorch.
Works on Windows, Linux and macOS (no bash needed).

    python run_suite.py                       # every test, profile picked from the GPU's memory
    python run_suite.py "G2 G9 G10"           # some tests
    python run_suite.py G2 --profile small    # force a profile
    python run_suite.py --list                # print the runs without starting them
    python run_suite.py --pack                # zip the results (without model files) to send back

Profiles (same experiments, sized to the GPU; every arm inside a test uses the same settings, so comparisons stay fair):
    small  GPUs with less than 10 GB (RTX 2060/3060 Ti/3070/4060/4070 laptop ...): Colab sizes, GPT-2 deltas kept in fp16, smaller G3 batch
    colab  10-20 GB (T4, RTX 3060 12 GB, 3080, 4070, 4080, 5070; Radeon RX 7800 XT, 7900 GRE, 9070 ...): the Colab sizes, 3 seeds
    full   20 GB and up (RTX 3090, 4090, 5090, A100 ...): larger models, 5 seeds
Every run writes results/<run>/final.json and is skipped once that exists, so stopping and re-running carries on.
Several GPUs: --gpus 0,1 spreads runs across them.
"""
import argparse, os, subprocess, sys, time

TESTS_DEFAULT = ["G2", "G9", "G10", "G1", "G4", "G5", "G6", "G7", "G8", "G11", "G3"]
PY = sys.executable

def gpu_memory_gb():
    try:
        import torch
        if torch.cuda.is_available(): return torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    except Exception: pass
    return 0.0

def profile_settings(p):
    if p == "full":
        return dict(SEEDS=[0, 1, 2, 3, 4], G2SIZE="medium", G1SIZE="medium", G1STEPS=20000, G4TASKS="modadd clock weekday plain".split(),
                    G4FFN="gelu swiglu bilinear cglu".split(), LM="gpt2-medium", G5TASKS="modadd clock weekday plain".split(),
                    G5ARCH="real-gelu real-swiglu cplx-rope-cmul cplx-phase-cmul cplx-rope-split".split(), G5D=384,
                    G9TASKS="modadd clock weekday plain".split(), G9ALL="potri fairy pot4".split(),
                    G10ARGS="--d 384 --layers 6 --ctx 256 --steps 20000".split(), G11ARGS="--d 256 --layers 4 --steps 6000".split(),
                    G3ARGS=["--delta_dtype", "fp16"])
    s = dict(SEEDS=[0, 1, 2], G2SIZE="small", G1SIZE="small", G1STEPS=5000, G4TASKS="modadd clock plain".split(), G4FFN="gelu bilinear cglu".split(),
             LM="gpt2", G5TASKS="modadd weekday plain".split(), G5ARCH="real-swiglu cplx-rope-cmul cplx-phase-cmul cplx-rope-split".split(), G5D=256,
             G9TASKS="modadd plain".split(), G9ALL=["potri"], G10ARGS="--d 256 --layers 4 --ctx 128 --steps 5000".split(),
             G11ARGS="--d 128 --layers 2 --steps 4000".split(), G3ARGS=[])
    if p == "small": s["G3ARGS"] = ["--delta_dtype", "fp16", "--batch", "16"]
    return s

def jobs_for(T, c):
    """Yields (name, argv, done_file_or_None, group). Jobs in one group may run side by side; groups run in order."""
    S = c["SEEDS"]
    if T == "G2":
        for s in S:
            for arm in "uniform hybrid gated plateau loss hedge".split():
                yield f"g2_{arm}_clean_s{s}", ["mix_skills.py", "--arm", arm, "--size", c["G2SIZE"], "--seed", str(s)], f"g2_{c['G2SIZE']}_{arm}_clean_s{s}", 0
            for arm in "uniform hybrid gated plateau".split():
                yield f"g2_{arm}_noise_s{s}", ["mix_skills.py", "--arm", arm, "--size", c["G2SIZE"], "--seed", str(s), "--noise"], f"g2_{c['G2SIZE']}_{arm}_noise_s{s}", 0
    elif T == "G4":
        for t in c["G4TASKS"]:
            for f in c["G4FFN"]:
                for s in S: yield f"g4_{t}_{f}_s{s}", ["complex_cyclic.py", "--task", t, "--ffn", f, "--seed", str(s)], None, 0
        for f in c["G4FFN"]: yield f"g4_modadd_{f}_wd1_s0", ["complex_cyclic.py", "--task", "modadd", "--ffn", f, "--wd", "1.0", "--seed", "0"], None, 0
    elif T == "G5":
        for t in c["G5TASKS"]:
            for ar in c["G5ARCH"]:
                for s in S: yield f"g5_{t}_{ar}_s{s}", ["complex_full.py", "--task", t, "--arch", ar, "--d", str(c["G5D"]), "--seed", str(s)], None, 0
            for s in S:
                base = ["complex_full.py", "--task", t, "--d", str(c["G5D"]), "--seed", str(s)]
                yield f"g5_{t}_impen_s{s}", base + ["--arch", "cplx-rope-cmul", "--im_pen", "1.0"], None, 0
                # G7's conditions inside the transformer: output-size penalty for both models, conjugate-mirror readout, digits on a 10-step clock
                yield f"g5_{t}_real_outpen_s{s}", base + ["--arch", "real-swiglu", "--out_pen", "0.1"], None, 0
                yield f"g5_{t}_cplx_outpen_s{s}", base + ["--arch", "cplx-rope-cmul", "--out_pen", "0.1"], None, 0
                yield f"g5_{t}_conj_s{s}", base + ["--arch", "cplx-rope-cmul", "--readout", "conj"], None, 0
                yield f"g5_{t}_conj_outpen_s{s}", base + ["--arch", "cplx-rope-cmul", "--readout", "conj", "--out_pen", "0.1"], None, 0
                yield f"g5_{t}_conj_dfour_outpen_s{s}", base + ["--arch", "cplx-rope-cmul", "--readout", "conj", "--digit_fourier", "1e-3", "--out_pen", "0.1"], None, 0
    elif T == "G6":   # tiny (minutes): always 5 seeds
        for p in "cart polar unit phase real".split():
            for s in range(5): yield f"g6_{p}_s{s}", ["polar_param.py", "--param", p, "--seed", str(s)], None, 0
        # the 'imaginary part of the output must be zero' condition, its magnitude-penalty control, and the same control on the real network
        for p in ("cart", "unit"):
            for s in range(5): yield f"g6_{p}_impen_s{s}", ["polar_param.py", "--param", p, "--readout", "re_pen", "--seed", str(s)], None, 0
        for p in ("cart", "real"):
            for l in ("0.1", "1"):
                for s in range(5): yield f"g6_{p}_mag{l}_s{s}", ["polar_param.py", "--param", p, "--readout", "re_magpen", "--pen", l, "--seed", str(s)], None, 0
    elif T == "G7":   # small: always 5 seeds
        for p in ("59", "97"):
            for ar in "C C-conj C-same R R-tied R-four R-four-L1 C-phaseW".split():
                for pen in ("0.0", "0.1"):
                    for s in range(5): yield f"g7_{ar}_pen{pen}_p{p}_s{s}", ["complex_math.py", "--arm", ar, "--pen", pen, "--p", p, "--seed", str(s)], None, 0
    elif T == "G8":   # small: always 5 seeds
        for p in ("59", "97"):
            for ar in "R R-pot R-tern C C-fairy C-pot4 C-potri C-conj C-conj-fairy C-conj-pot4 C-conj-potri".split():
                for pen in ("0.0", "0.1"):
                    for s in range(5): yield f"g8_{ar}_pen{pen}_p{p}_s{s}", ["cheap_math.py", "--arm", ar, "--pen", pen, "--p", p, "--seed", str(s)], None, 0
    elif T == "G9":
        for t in c["G9TASKS"]:
            for s in S:
                base = ["--task", t, "--d", str(c["G5D"]), "--seed", str(s)]
                for ar in ("real-swiglu", "cplx-rope-cmul"): yield f"g9_{t}_{ar}_float_s{s}", ["complex_full.py", "--arch", ar] + base, None, 0
                for q in c["G9ALL"]: yield f"g9_{t}_cplx_{q}_s{s}", ["complex_full.py", "--arch", "cplx-rope-cmul", "--wq", q] + base, None, 0
                yield f"g9_{t}_real_pot_s{s}", ["complex_full.py", "--arch", "real-swiglu", "--wq", "pot"] + base, None, 0
                for q in ("fairy2", "potri"): yield f"g9_{t}_cplx_{q}_blk_s{s}", ["complex_full.py", "--arch", "cplx-rope-cmul", "--wq", q, "--wq_scope", "blocks"] + base, None, 0
                for q in ("tern", "pot"): yield f"g9_{t}_real_{q}_blk_s{s}", ["complex_full.py", "--arch", "real-swiglu", "--wq", q, "--wq_scope", "blocks"] + base, None, 0
    elif T == "G10":
        yield "data", ["prepare_data.py"], "@data", 0
        for s in S:
            for ar in "real real-tern real-pot cplx cplx-fairy2 cplx-potri".split():
                yield f"g10_{ar}_s{s}", ["text_cheap.py", "--arm", ar, "--seed", str(s)] + c["G10ARGS"], None, 1
    elif T == "G11":
        for t in ("modadd", "plain"):
            for s in S:
                for tag, extra in (("real", ["--arch", "real-swiglu"]), ("real_pot", ["--arch", "real-swiglu", "--wq", "pot"]),
                                   ("cplx", ["--arch", "cplx-rope-cmul"]), ("cplx_potri", ["--arch", "cplx-rope-cmul", "--wq", "potri"])):
                    yield f"g11_{t}_{tag}_s{s}", ["landscape.py", "--task", t, "--seed", str(s)] + extra + c["G11ARGS"], None, 0
    elif T == "G3":   # stages depend on each other: each its own group, one at a time
        lm = c["LM"]; g = 0
        for s in (0, 1): yield f"g3_finetune_s{s}", ["merge_lm.py", "--stage", "finetune", "--model", lm, "--seed", str(s)] + c["G3ARGS"], None, g; g += 1
        yield "g3_merges", ["merge_lm.py", "--stage", "merges", "--model", lm, "--seed", "0"] + c["G3ARGS"], None, g; g += 1
        for gr in "neuron attn mlp random tensor early late".split():
            yield f"g3_mix_{gr}", ["merge_lm.py", "--stage", "mix", "--gran", gr, "--model", lm, "--seed", "0"] + c["G3ARGS"], None, g; g += 1
        yield "g3_knockout", ["merge_lm.py", "--stage", "knockout", "--model", lm, "--seed", "0"] + c["G3ARGS"], None, g
    elif T == "G1":
        sz, st = c["G1SIZE"], c["G1STEPS"]
        yield "data", ["prepare_data.py"], "@data", 0
        yield f"{sz}_ref", ["mix_text.py", "--arm", "ref", "--size", sz, "--steps", str(st // 4), "--seed", "100", "--name", f"{sz}_ref"], f"{sz}_ref", 1
        for s in S:
            for arm in "uniform loss hybrid gated excess plateau".split():
                yield f"{sz}_{arm}_s{s}", ["mix_text.py", "--arm", arm, "--size", sz, "--steps", str(st), "--seed", str(s), "--ref", os.path.join("results", f"{sz}_ref", "final.json")], f"{sz}_{arm}_s{s}", 2
        yield "g1_analyze", ["analyze.py", "--size", sz], "@never", 3
    else:
        sys.exit(f"unknown test {T}")

def is_done(done):
    if done is None: return False
    if done == "@data": return os.path.exists(os.path.join("data", "prose", "train.bin"))
    if done == "@never": return False
    return os.path.exists(os.path.join("results", done, "final.json"))

def finish(running, failed):
    for rn, p, lg in running:
        rc = p.wait(); lg.close()
        if rc != 0 and rn == "data":    # no internet / no `datasets`: build the local data set instead
            print("  download failed; building the local data set (python prepare_data.py --local)", flush=True)
            rc = subprocess.call([PY, "prepare_data.py", "--local"])
        if rc != 0: failed.append(rn)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="?", default=" ".join(TESTS_DEFAULT)); ap.add_argument("--profile", default="auto", choices=["auto", "small", "colab", "full"])
    ap.add_argument("--gpus", default="0"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--pack", action="store_true", help="zip results/ (without the large .pt model files) into results.zip to send back")
    a = ap.parse_args(); os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if a.pack:
        import zipfile; n = 0
        with zipfile.ZipFile("results.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk("results"):
                for f in files:
                    if not f.endswith(".pt"): z.write(os.path.join(root, f)); n += 1
        print(f"results.zip: {n} files, {os.path.getsize('results.zip') / 2**20:.1f} MB"); return
    prof = a.profile
    if prof == "auto":
        gb = gpu_memory_gb(); prof = "small" if gb < 10 else "colab" if gb < 20 else "full"
        print(f"GPU memory {gb:.1f} GB -> profile '{prof}'" if gb else "No CUDA GPU found: runs will use the CPU (very slow). Profile 'small'.")
    c = profile_settings(prof); gpus = a.gpus.split(","); os.makedirs("results", exist_ok=True); os.makedirs("logs", exist_ok=True)
    tests = a.tests.replace(",", " ").split(); failed = []
    for T in tests:
        jobs = list(jobs_for(T, c))
        if a.list:
            for n, argv, d, g in jobs: print(T, g, n, " ".join(argv))
            continue
        for grp in sorted({j[3] for j in jobs}):
            running = []
            for n, argv, done, g in (j for j in jobs if j[3] == grp):
                if is_done(done): continue
                gpu = gpus[len(running) % len(gpus)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONIOENCODING="utf-8")
                print(f"[{time.strftime('%H:%M')}] {T} {n} on GPU {gpu}", flush=True)
                log = open(os.path.join("logs", f"{n}.log"), "w", encoding="utf-8")
                running.append((n, subprocess.Popen([PY] + argv, stdout=log, stderr=subprocess.STDOUT, env=env), log))
                if len(running) == len(gpus):
                    finish(running, failed); running = []
            finish(running, failed)
    if a.list: return
    subprocess.call([PY, "analyze_suite.py"])
    if failed:
        print(f"\n{len(failed)} run(s) failed; see logs/<name>.log: " + ", ".join(failed[:20]))
        print("Out of memory ('CUDA out of memory' in the log)? Re-run with --profile small. Anything else: send the log.")
    print("Summary: results/SUITE_SUMMARY.md")

if __name__ == "__main__":
    main()
