"""Check that this computer can run the whole GPU suite, before spending hours on it.

    python check_env.py            # checks + a short run of every test at its real size (about 5-15 minutes)
    python check_env.py --quick    # checks only, no test runs

It reports: GPU, memory, whether this PyTorch build supports the card, bf16 support, missing packages,
then runs each test for a few steps at the size the suite will use on this GPU and reports pass/fail,
peak GPU memory, and seconds per step. Paste the output to whoever asked you to run the suite.
"""
import argparse, importlib, os, platform, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))

def line(k, v, ok=True): print(f"  {'OK ' if ok else 'XX '} {k:28s} {v}")

def checks():
    print("== Computer"); line("Python", sys.version.split()[0], sys.version_info >= (3, 9)); line("System", f"{platform.system()} {platform.release()}")
    bad = []
    for mod in ("torch", "numpy", "transformers", "datasets", "scipy"):
        try: m = importlib.import_module(mod); line(mod, getattr(m, "__version__", "?"))
        except Exception as e: line(mod, f"missing ({e.__class__.__name__})", False); bad.append(mod)
    if "torch" in bad: print("\nInstall PyTorch first: see docs/HOME_GPU_SETUP.md"); sys.exit(1)
    import torch
    v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]); line("PyTorch >= 2.3", torch.__version__, v >= (2, 3))
    print("== GPU")
    if not torch.cuda.is_available():
        line("CUDA GPU", "not visible to PyTorch", False)
        print("\n  PyTorch cannot see a GPU. If this computer has one, usually the CPU-only PyTorch was installed or the driver is old.\n  NVIDIA: reinstall PyTorch with the CUDA command in docs/HOME_GPU_SETUP.md and update the driver.\n  AMD Radeon: PyTorch needs AMD's ROCm build: docs/HOME_GPU_SETUP.md, AMD section.\n  No GPU at all: the suite still runs on the CPU with smaller sizes (profile 'cpu').")
        print("== Profile the suite will use: cpu"); return "cpu"
    p = torch.cuda.get_device_properties(0); gb = p.total_memory / 2 ** 30; amd = torch.version.hip is not None
    line("Card", p.name); line("Memory", f"{gb:.1f} GB"); archs = torch.cuda.get_arch_list()
    if amd:   # AMD Radeon through ROCm: PyTorch still calls the device "cuda"
        gfx = getattr(p, "gcnArchName", "?").split(":")[0]; line("Backend", f"ROCm / HIP {torch.version.hip}"); line("GPU architecture", gfx)
        supported = gfx in archs or not archs or os.environ.get("HSA_OVERRIDE_GFX_VERSION")
        line("This PyTorch supports the card", "yes" if gfx in archs else f"not listed (build has {', '.join(archs) or '?'}); testing anyway", True)
    else:
        cc = f"sm_{p.major}{p.minor}"; line("Backend", f"CUDA {torch.version.cuda}"); line("Compute capability", cc)
        supported = cc in archs or any(a.startswith("compute_") and int(a[8:]) <= p.major * 10 + p.minor for a in archs)
        line("This PyTorch supports the card", "yes" if supported else f"NO (build has {', '.join(archs)})", supported)
    try:
        x = torch.randn(64, 64, device="cuda"); z = torch.complex(x, x); (z @ z.T).abs().sum().item()   # the suite needs complex matrix products
        line("GPU computes (incl. complex)", "yes"); supported = True
    except Exception as e:
        line("GPU computes (incl. complex)", f"NO: {str(e)[:120]}", False); supported = False
    if not supported:
        if amd: print("\n  AMD card not working with this PyTorch. RX 7800 XT / 7700 XT (gfx1101): try  HSA_OVERRIDE_GFX_VERSION=11.0.0  (Linux/WSL), see docs/HOME_GPU_SETUP.md, AMD section.")
        else: print("\n  Reinstall PyTorch built for this card (RTX 50-series needs the CUDA 12.8 build): docs/HOME_GPU_SETUP.md")
        return None
    line("bf16 (faster mixed precision)", "yes" if torch.cuda.is_bf16_supported() else "no: runs in fp32 (fine, slower)")
    if torch.cuda.device_count() > 1: line("GPUs", f"{torch.cuda.device_count()} (use: python run_suite.py --gpus 0,1)")
    free = shutil.disk_usage(HERE).free / 2 ** 30; line("Free disk", f"{free:.0f} GB (need ~5 GB)", free > 5)
    prof = "small" if gb < 10 else "colab" if gb < 20 else "full"; print(f"== Profile the suite will use: {prof}")
    return prof

def smokes(prof):
    from run_suite import profile_settings
    c = profile_settings(prof); g2, g1 = c["G2SIZE"], c["G1SIZE"]; d5 = str(c["G5D"])
    return [  # (test, script, args, steps it runs)
        ("G2", "mix_skills.py", ["--arm", "hybrid", "--size", g2, "--steps", "30", "--eval_every", "30"], 30),
        ("G4", "complex_cyclic.py", ["--task", "modadd", "--ffn", "cglu"] + c["G4ARGS"] + ["--steps", "30", "--eval_every", "30"], 30),
        ("G5/G9 real", "complex_full.py", ["--task", "modadd", "--arch", "real-swiglu", "--d", d5] + c["G5ARGS"] + ["--steps", "30", "--eval_every", "30"], 30),
        ("G5/G9 complex", "complex_full.py", ["--task", "modadd", "--arch", "cplx-rope-cmul", "--wq", "potri", "--d", d5] + c["G5ARGS"] + ["--steps", "30", "--eval_every", "30"], 30),
        ("G6", "polar_param.py", ["--param", "unit", "--steps", "50"], 50),
        ("G7", "complex_math.py", ["--arm", "C-conj", "--steps", "50"], 50),
        ("G8", "cheap_math.py", ["--arm", "C-conj-potri", "--steps", "50"], 50),
        ("G10", "text_cheap.py", ["--arm", "cplx-potri"] + c["G10ARGS"][:-1] + ["30", "--eval_every", "30", "--eval_batches", "2"], 30),
        ("G11", "landscape.py", ["--task", "modadd", "--arch", "cplx-rope-cmul", "--wq", "potri"] + c["G11ARGS"][:-1] + ["20", "--probe_every", "20", "--power_iters", "3", "--hutch", "2", "--grid", "3"], 20),
        ("G12", "physics_wave.py", ["--arm", "ring-sphere", "--steps", "50"], 50),
        ("G13", "physics_tf.py", ["--arm", "ring", "--d", d5] + c["G13ARGS"] + ["--steps", "30", "--eval_every", "30"], 30),
        ("G15", "cheap_math.py", ["--arm", "C-conj-psk8", "--steps", "50"], 50),
        ("G17", "llm_numbers.py", ["--arm", "helix-lock"] + c["G17ARGS"] + ["--steps", "30", "--eval_every", "30"], 30),
        ("G21", "physics_wave.py", ["--arm", "tuner", "--J", "8", "--sphere", "--wq", "pot", "--steps", "50"], 50),
        ("G21 llm", "llm_numbers.py", ["--arm", "tuner", "--J", "16"] + c["G17ARGS"] + ["--steps", "30", "--eval_every", "30"], 30),
        ("G22", "absurd_distill.py", ["--arm", "junk", "--pcs", "16"] + c["G22ARGS"] + ["--steps", "30", "--parent_steps", "30"], 60),
        ("G23", "absurd_text.py", ["--arm", "conlang", "--pcs", "16"] + c["G23ARGS"] + ["--steps", "30", "--parent_steps", "30"], 60),
        ("G25", "absurd_distill.py", ["--arm", "junk", "--pcs", "16", "--pc_drop", "periodic:3"] + c["G22ARGS"] + ["--steps", "30", "--parent_steps", "30"], 60),
        ("G20 text", "modal_suite.py", ["--modality", "text", "--arm", "adaptive"] + c["G20ARGS"] + ["--steps", "30", "--eval_every", "30"], 30),
        ("G20 omni", "modal_suite.py", ["--modality", "omni", "--arm", "pot"] + c["G20ARGS"] + ["--steps", "30", "--eval_every", "30", "--n_train", "512", "--n_test", "256", "--audio", "sounds"], 30),
        ("G1", "mix_text.py", ["--arm", "uniform", "--size", g1, "--steps", "30", "--eval_every", "30", "--name", "smoke"], 30),
    ] + ([
        ("G3", "merge_lm.py", ["--stage", "finetune", "--model", c["LM"], "--steps_single", "5", "--steps_all", "5", "--n_test", "5"] + c["G3ARGS"], 40),
        ("G3 mix", "merge_lm.py", ["--stage", "mix", "--gran", "neuron", "--model", c["LM"], "--mix_steps", "10", "--n_test", "5"] + c["G3ARGS"], 10),
    ] if c["G3"] else [])

WRAP = ("import runpy, sys, time, torch\nsys.argv = sys.argv[1:]\nt = time.time()\n"
        "try:\n    runpy.run_path(sys.argv[0], run_name='__main__')\nfinally:\n"
        "    print(f'@@PEAK {(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 2**30:.2f} @@SEC {time.time() - t:.1f}', flush=True)\n")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--only", default="")
    ap.add_argument("--cpu_profile", default="", help=argparse.SUPPRESS)   # developer check of the short runs without a GPU
    a = ap.parse_args(); prof = checks() or a.cpu_profile or None
    if prof is None or a.quick: return
    work = tempfile.mkdtemp(prefix="ttl_check_"); print(f"== Short runs at full size (scratch folder {work})")
    print("   building a small local data set ..."); subprocess.run([sys.executable, os.path.join(HERE, "prepare_data.py"), "--local", "--cap_mb", "2"], cwd=work, capture_output=True)
    wrap = os.path.join(work, "_wrap.py"); open(wrap, "w").write(WRAP); env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=HERE)
    rows = []
    for test, script, args, steps in smokes(prof):
        if a.only and not test.startswith(a.only): continue
        t0 = time.time()
        r = subprocess.run([sys.executable, wrap, os.path.join(HERE, script), *args, "--out", os.path.join(work, "results")], cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = r.stdout + r.stderr; peak = sec = None
        for l in out.splitlines():
            if l.startswith("@@PEAK"): peak, sec = float(l.split()[1]), float(l.split()[3])
        ok = r.returncode == 0; msg = "" if ok else ("OUT OF MEMORY" if "out of memory" in out.lower() else "could not download GPT-2 from Hugging Face (needs internet; retry)" if "Can't load" in out else out.strip().splitlines()[-1][:150] if out.strip() else "failed")
        rows.append((test, ok, peak, (sec or time.time() - t0) / steps)); print(f"  {'OK ' if ok else 'XX '} {test:14s} peak {peak if peak is not None else '?':>5} GB   ~{rows[-1][3]:.2f} s/step (incl. start-up)  {msg}", flush=True)
    bad = [t for t, ok, *_ in rows if not ok]
    print("\n== Result:", "everything runs on this machine. Start with:  python run_suite.py" if not bad else f"{len(bad)} test(s) failed: {', '.join(bad)}")
    if bad: print("   Out of memory: try  python run_suite.py --profile small   (or skip that test). Other errors: send this output.")
    shutil.rmtree(work, ignore_errors=True)

if __name__ == "__main__":
    main()
