"""Run the GPU test suite (docs/GPU_TEST_PLAN.md) on an NVIDIA GPU (Colab, Kaggle, rented, gaming PC) or an AMD Radeon with ROCm PyTorch.
Works on Windows, Linux and macOS (no bash needed).

    python run_suite.py                       # every test, profile picked from the GPU's memory
    python run_suite.py "G2 G9 G10"           # some tests
    python run_suite.py G2 --profile small    # force a profile
    python run_suite.py --list                # print the runs without starting them
    python run_suite.py --prefetch            # download data + GPT-2 once (online); then
    python run_suite.py --offline             # run with no internet at all
    python run_suite.py --pack                # zip the results (without model files) to send back

Profiles (same experiments, sized to the machine; every arm inside a test uses the same settings, so comparisons stay fair):
    cpu    no GPU: the small sizes of the original CPU experiments, several runs side by side; G3 left out
    small  GPUs with less than 10 GB (RTX 2060/3060 Ti/3070/4060/4070 laptop ...): Colab sizes, GPT-2 deltas kept in fp16, smaller G3 batch
    colab  10-20 GB (T4, RTX 3060 12 GB, 3080, 4070, 4080, 5070; Radeon RX 7800 XT, 7900 GRE, 9070 ...): the Colab sizes, 3 seeds
    full   20 GB and up (RTX 3090, 4090, 5090, A100 ...): larger models, 5 seeds
Every run writes results/<run>/final.json and is skipped once that exists, so stopping and re-running carries on.
Several GPUs: --gpus 0,1 spreads runs across them.
"""
import argparse, os, subprocess, sys, time

TESTS_DEFAULT = ["G25", "G17", "G21", "G22", "G23", "G24", "G16", "G20", "G19", "G2", "G9", "G10", "G1", "G4", "G5", "G6", "G7", "G8", "G12", "G13", "G15", "G14", "G11", "G3", "G18"]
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
                    G3ARGS=["--delta_dtype", "fp16"], G4ARGS=[], G5ARGS=[], G13ARGS=["--layers", "4", "--steps", "20000"], G17ARGS=["--d", "768", "--layers", "6", "--heads", "12"], G20ARGS="--d 256 --layers 6 --steps 20000 --n_train 50000 --n_test 5000 --audio speechcommands".split(),
                    G22ARGS="--d 256 --layers 4 --steps 3000".split(), G23ARGS="--d 384 --layers 6 --heads 6 --ctx 256 --parent_steps 20000 --steps 5000 --batch 64".split(), G3=True)
    s = dict(SEEDS=[0, 1, 2], G2SIZE="small", G1SIZE="small", G1STEPS=5000, G4TASKS="modadd clock plain".split(), G4FFN="gelu bilinear cglu".split(),
             LM="gpt2", G5TASKS="modadd weekday plain".split(), G5ARCH="real-swiglu cplx-rope-cmul cplx-phase-cmul cplx-rope-split".split(), G5D=256,
             G9TASKS="modadd plain".split(), G9ALL=["potri"], G10ARGS="--d 256 --layers 4 --ctx 128 --steps 5000".split(),
             G11ARGS="--d 128 --layers 2 --steps 4000".split(), G3ARGS=[], G4ARGS=[], G5ARGS=[], G13ARGS=["--layers", "4", "--steps", "20000"], G17ARGS=["--d", "256", "--layers", "4"], G20ARGS="--d 128 --layers 4 --steps 6000 --n_train 20000 --n_test 2000".split(),
             G22ARGS="--d 128 --layers 4 --steps 2000".split(), G23ARGS="--d 256 --layers 4 --ctx 128 --parent_steps 8000 --steps 3000".split(), G3=True)
    if p == "small": s["G3ARGS"] = ["--delta_dtype", "fp16", "--batch", "16"]
    if p == "cpu":   # no GPU: the sizes the original CPU experiments used (hours, not days); G3 (GPT-2) is left out
        s.update(G2SIZE="tiny", G1SIZE="tiny", G1STEPS=2000, G4TASKS="modadd plain".split(), G4ARGS="--d 64 --layers 2 --steps 6000".split(),
                 G5TASKS="modadd plain".split(), G5ARCH="real-swiglu cplx-rope-cmul".split(), G5D=64, G5ARGS="--layers 2 --steps 6000 --eval_every 250".split(),
                 G9TASKS="modadd plain".split(), G10ARGS="--d 64 --layers 2 --ctx 64 --batch 32 --steps 2000".split(),
                 G11ARGS="--d 64 --layers 2 --steps 3000 --power_iters 10 --hutch 4".split(), G13ARGS="--layers 2 --steps 6000".split(), G17ARGS="--d 128 --layers 2 --steps 8000".split(), G20ARGS="--d 64 --layers 2 --steps 2000 --n_train 5000 --n_test 1000".split(),
                 G22ARGS="--d 128 --layers 2 --steps 1500".split(), G23ARGS="--d 128 --layers 2 --ctx 64 --parent_steps 3000 --steps 1500".split(), G3=False)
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
                for s in S: yield f"g4_{t}_{f}_s{s}", ["complex_cyclic.py", "--task", t, "--ffn", f, "--seed", str(s)] + c["G4ARGS"], None, 0
        for f in c["G4FFN"]: yield f"g4_modadd_{f}_wd1_s0", ["complex_cyclic.py", "--task", "modadd", "--ffn", f, "--wd", "1.0", "--seed", "0"] + c["G4ARGS"], None, 0
    elif T == "G5":
        for t in c["G5TASKS"]:
            for ar in c["G5ARCH"]:
                for s in S: yield f"g5_{t}_{ar}_s{s}", ["complex_full.py", "--task", t, "--arch", ar, "--d", str(c["G5D"]), "--seed", str(s)] + c["G5ARGS"], None, 0
            for s in S:
                base = ["complex_full.py", "--task", t, "--d", str(c["G5D"]), "--seed", str(s)] + c["G5ARGS"]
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
                base = ["--task", t, "--d", str(c["G5D"]), "--seed", str(s)] + c["G5ARGS"]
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
    elif T == "G12":  # physics / wave-function constraints on the a + b mod p network (small: always 5 seeds)
        for p in ("59", "97"):
            for ar in "R ring-L1 box-L1 band-low kinetic wave-init sphere unitary ring-sphere".split():
                for pen in ("0.0", "0.1"):
                    for s in range(5): yield f"g12_{ar}_pen{pen}_p{p}_s{s}", ["physics_wave.py", "--arm", ar, "--pen", pen, "--p", p, "--seed", str(s)], None, 0
    elif T == "G13":  # wave / boundary priors on the transformer's digit embeddings, and sphere embeddings
        for t in ("plain", "modadd"):
            for s in S:
                for ar in ("free", "ring", "box", "sphere"):
                    yield f"g13_{t}_{ar}_s{s}", ["physics_tf.py", "--task", t, "--arm", ar, "--d", str(c["G5D"]), "--seed", str(s)] + c["G13ARGS"], None, 0
    elif T == "G14":  # embedding geometry of every saved table (G12, G13, G10 text models): run after them
        yield "g14_geometry", ["embed_geometry.py", "results"], "@never", 0
    elif T == "G15":  # waves read as physics: collapse onto measured / random / weakest modes, width (mode counting), phase-grid weights, probes
        for s in range(5):
            for S_ in ("100", "300", "1000"):
                for mode in ("measured", "random", "weakest"):
                    yield f"g15_collapse{S_}{mode}_s{s}", ["physics_wave.py", "--arm", "collapse", "--collapse_at", S_, "--collapse_mode", mode, "--seed", str(s)], None, 0
            for dd in ("2", "4", "6", "8", "12", "16"):
                yield f"g15_width_R_d{dd}_s{s}", ["physics_wave.py", "--arm", "R", "--pen", "0.1", "--d", dd, "--seed", str(s)], None, 0
                yield f"g15_width_ring_d{dd}_s{s}", ["physics_wave.py", "--arm", "ring-L1", "--d", dd, "--seed", str(s)], None, 0
            for p in ("59", "97"):   # adaptive collapse: the model picks its own band (gentle and aggressive settings)
                for cv, pa in (("0.9", "3"), ("0.7", "2")):
                    yield f"g15_adaptive_c{cv}p{pa}_p{p}_s{s}", ["physics_wave.py", "--arm", "adaptive", "--cover", cv, "--patience", pa, "--p", p, "--seed", str(s)], None, 0
            for ar in ("C-psk8", "C-psk16", "C-conj-psk8", "C-conj-psk16", "C-conj-apsk8", "C-conj-apsk16"):
                for pen in ("0.0", "0.1"): yield f"g15_{ar}_pen{pen}_s{s}", ["cheap_math.py", "--arm", ar, "--pen", pen, "--seed", str(s)], None, 0
        yield "g15_quantum_probe", ["quantum_probe.py", "--g12", "results", "--out", "results", "--seeds", "5"], "@never", 1
    elif T == "G16":  # geometry of real pretrained LLMs' token embeddings (download only, no training)
        yield "g16_llm_geometry", ["llm_geometry.py", "--out", "results"] + (["--models", "gpt2,EleutherAI/pythia-160m"] if c["G3"] is False else []), "@never", 0
    elif T == "G17":  # LLM-style number tokens: helix (wave) embeddings vs pre-trained GPT-2 embeddings vs from scratch
        for s in S:
            for ar in ("free", "pretrained", "helix-init", "helix-lock", "collapse", "sphere"):
                if ar == "pretrained" and not c["G3"]: continue
                yield f"g17_{ar}_s{s}", ["llm_numbers.py", "--arm", ar, "--seed", str(s)] + c["G17ARGS"], None, 0
            for cv, pa in (("0.9", "3"), ("0.7", "2")):   # adaptive collapse on the number embeddings
                yield f"g17_adaptive_c{cv}p{pa}_s{s}", ["llm_numbers.py", "--arm", "adaptive", "--cover", cv, "--patience", pa, "--seed", str(s)] + c["G17ARGS"], None, 0
    elif T == "G21":  # combinations: everything that worked, stacked; the frequency tuner; golden-rule (gradient-drive) selection
        SMALL = ["--arm R", "--arm adaptive --cover 0.7 --patience 2 --sphere", "--arm adaptive --cover 0.7 --patience 2 --score grad",
                 "--arm adaptive --cover 0.7 --patience 2 --min_waves 3", "--arm adaptive --cover 0.7 --patience 2 --score both --min_waves 3 --sphere",
                 "--arm collapse --collapse_at 100 --collapse_mode grad", "--arm collapse --collapse_at 50 --collapse_mode grad", "--arm collapse --collapse_at 100 --sphere",
                 "--arm tuner --J 8", "--arm tuner --J 8 --sphere", "--arm tuner --J 8 --lr 3e-3",
                 "--arm R --wq pot", "--arm ring-L1 --wq pot", "--arm collapse --collapse_at 100 --sphere --wq pot", "--arm adaptive --cover 0.7 --patience 2 --min_waves 3 --wq pot",
                 "--arm R --wq tern", "--arm collapse --collapse_at 100 --sphere --wq tern"]
        for s in range(5):
            for i, a_ in enumerate(SMALL):
                for p in ("59", "97"): yield f"g21_small{i}_p{p}_s{s}", ["physics_wave.py", *a_.split(), "--p", p, "--seed", str(s), "--steps", "8000"], None, 0
            for a_ in ("--arm tuner --J 8 --sphere", "--arm tuner --J 8 --wq pot", "--arm tuner --J 8 --w_lr 0", "--arm tuner --J 4 --d 8 --exclusion 0.1"):
                for p in ("59", "97"): yield f"g21_tuner_{'_'.join(a_.split()[3:]).replace('--', '')}_p{p}_s{s}", ["physics_wave.py", *a_.split(), "--p", p, "--seed", str(s), "--steps", "8000"], None, 0
            for dd in ("4", "6", "8"):
                for a_ in ("--arm R", "--arm ring-L1", "--arm collapse --collapse_at 100", "--arm tuner --J 4"):
                    yield f"g21_width{dd}_{a_.split()[1]}_s{s}", ["physics_wave.py", *a_.split(), "--d", dd, "--seed", str(s), "--steps", "8000"], None, 0
        LLM = ["--arm tuner --J 16 --w_lr 0", "--arm tuner --J 4 --w_lr 0 --tinit helix", "--arm tuner --J 16 --tinit helix", "--arm tuner --J 16 --w_lr 1e-3", "--arm tuner --J 16", "--arm adaptive --cover 0.9 --patience 3 --basis fourier --score grad", "--arm adaptive --cover 0.9 --patience 3 --basis fourier",
               "--arm adaptive --cover 0.9 --patience 3 --score grad", "--arm adaptive --cover 0.9 --patience 3 --basis eigen"]
        for s in S:
            for i, a_ in enumerate(LLM): yield f"g21_llm{i}_s{s}", ["llm_numbers.py", *a_.split(), "--seed", str(s)] + c["G17ARGS"], None, 0
    elif T == "G22":  # "absurdity anomaly": a student learns from a trained parent's answers on NONSENSE prompts only (number-token transformer)
        for s in S:
            for ar, ini, extra in (("labels", "same", []), ("real", "same", []), ("junk", "same", []), ("junk", "diff", []), ("format", "same", []), ("ood", "same", []),
                                   ("swap", "same", []), ("noise", "same", []), ("junk+labels", "same", []), ("real", "same", ["--T", "4"]), ("junk", "same", ["--T", "4"]),
                                   ("real", "diff", []), ("junk", "same", ["--student", "tuner"]), ("labels", "same", ["--student", "tuner"])):
                yield f"g22_{ar}_{ini}{'_' + '_'.join(extra[1::2]) if extra else ''}_s{s}", ["absurd_distill.py", "--arm", ar, "--init", ini, "--seed", str(s), *extra] + c["G22ARGS"], None, 0
            for ar in ("wrong", "right", "real"):
                yield f"g22_weak_{ar}_s{s}", ["absurd_distill.py", "--arm", ar, "--parent", "weak", "--seed", str(s)] + c["G22ARGS"], None, 0
    elif T == "G23":  # the same at SENTENCE level: a GPT-style byte model on English; student copies the parent on word salad / scrambled words / random letters / bytes
        yield "data", ["prepare_data.py"], "@data", -1
        for s in S:
            for ar, ini, extra in (("labels", "same", []), ("real", "same", []), ("junk", "same", []), ("junk", "diff", []), ("salad", "same", []), ("shuffle", "same", []),
                                   ("letters", "same", []), ("bytes", "same", []), ("real", "same", ["--T", "4"]), ("junk+labels", "same", [])):
                yield f"g23_{ar}_{ini}{'_T4' if extra else ''}_s{s}", ["absurd_text.py", "--arm", ar, "--init", ini, "--seed", str(s), *extra] + c["G23ARGS"], None, 1
            for pos in ("tuner", "frozen", "rope", "rope-tuner"):   # G21's tuner on positions in a real text model, against RoPE (the modern-LLM baseline)
                yield f"g23_labels_pos{pos}_s{s}", ["absurd_text.py", "--arm", "labels", "--pos", pos, "--seed", str(s)] + c["G23ARGS"], None, 1
    elif T == "G25":  # what the noise modes encode (interpretability) + the causal test: remove the parent's "clock" modes vs random ones
        yield "data", ["prepare_data.py"], "@data", -1
        for s in S:   # group 0 trains the parents (as the G22 / G23 junk runs do) and the full-junk reference
            yield f"g22_junk_same_s{s}", ["absurd_distill.py", "--arm", "junk", "--init", "same", "--seed", str(s)] + c["G22ARGS"], None, 0
            yield f"g23_junk_same_s{s}", ["absurd_text.py", "--arm", "junk", "--init", "same", "--seed", str(s)] + c["G23ARGS"], None, 0
            yield f"g24_num_junk_pc64_s{s}", ["absurd_distill.py", "--arm", "junk", "--pcs", "64", "--seed", str(s)] + c["G22ARGS"], None, 0
        yield "g25_mode_interp", ["mode_interp.py", "--results", "results"], "@never", 1
        for s in S:
            for drop in ("periodic:4", "random:4", "matched:4", "periodic:8", "random:8", "matched:8"):
                yield f"g25_drop_{drop.replace(':', '')}_s{s}", ["absurd_distill.py", "--arm", "junk", "--pcs", "64", "--pc_drop", drop, "--seed", str(s)] + c["G22ARGS"], None, 2
    elif T == "G24":  # anti-training: the shape of a model's wrongness; copy only its top-K "noise modes"; a made-up language (run after G22, G23)
        for s in S:
            for k in ("4", "16", "64"):
                yield f"g24_num_junk_pc{k}_s{s}", ["absurd_distill.py", "--arm", "junk", "--pcs", k, "--seed", str(s)] + c["G22ARGS"], None, 0
                yield f"g24_text_junk_pc{k}_s{s}", ["absurd_text.py", "--arm", "junk", "--pcs", k, "--seed", str(s)] + c["G23ARGS"], None, 0
            for k in ("4", "16"): yield f"g24_num_format_pc{k}_s{s}", ["absurd_distill.py", "--arm", "format", "--pcs", k, "--seed", str(s)] + c["G22ARGS"], None, 0
            for ini in ("same", "diff"): yield f"g24_text_conlang_{ini}_s{s}", ["absurd_text.py", "--arm", "conlang", "--init", ini, "--seed", str(s)] + c["G23ARGS"], None, 0
        yield "g24_anti_probe", ["anti_probe.py", "--g22", "results", "--g23", "results", "--out", "results"], "@never", 1
    elif T == "G18":  # inference benchmark of every saved model: accuracy, latency, throughput, generation speed, memory
        yield "g18_infer_bench", ["infer_bench.py", "results"], "@never", 0
    elif T == "G20":  # the same experiment across modalities: text (LLM baseline) first, then image, video, audio, omni
        yield "data", ["prepare_data.py"], "@data", -1
        for mod in ("text", "image", "video", "audio", "omni"):
            for s in S:
                for ar in ("base", "sphere", "adaptive", "pot"):
                    yield f"g20_{mod}_{ar}_s{s}", ["modal_suite.py", "--modality", mod, "--arm", ar, "--seed", str(s)] + c["G20ARGS"], None, 0 if mod == "text" else 1   # the text (LLM) baseline runs first
    elif T == "G19":  # geometry of pretrained models of every kind (LLM baseline gpt2 first), then of G20's own models
        yield "g19_pretrained", ["multimodal_geometry.py", "--out", "results"], "@never", 0
        yield "g19_own", ["-c", "import glob, subprocess, sys; f = sorted(glob.glob('results/g20_*/pos_*.npy')); f and subprocess.call([sys.executable, 'multimodal_geometry.py', '--npy', *f, '--out', 'results/g19_own'])"], "@never", 1
    elif T == "G3":   # stages depend on each other: each its own group, one at a time
        if not c["G3"]: print("G3 (GPT-2 merging) is left out without a GPU: a 124M-parameter model is too slow on a CPU."); return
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

OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}

def prefetch(c):
    """Download everything the suite needs from the internet, so later runs work offline."""
    print("Data set (prose / code / maths) ...", flush=True)
    if subprocess.call([PY, "prepare_data.py"]) != 0: subprocess.call([PY, "prepare_data.py", "--local"])
    if c["G3"]:
        print(f"GPT-2 weights ({c['LM']}) for G3 and G17 ...", flush=True)
        subprocess.call([PY, "-c", f"from transformers import GPT2LMHeadModel, GPT2TokenizerFast; GPT2LMHeadModel.from_pretrained('{c['LM']}'); GPT2LMHeadModel.from_pretrained('gpt2'); GPT2TokenizerFast.from_pretrained('gpt2'); print('ok')"])
    print("Datasets for G20 (CIFAR-10, MNIST" + (", Speech Commands" if c["G3"] and "speechcommands" in c["G20ARGS"] else "") + ") ...", flush=True)
    subprocess.call([PY, "-c", "import torchvision; torchvision.datasets.CIFAR10('data/vision', download=True); torchvision.datasets.MNIST('data/vision', download=True); print('ok')"])
    if "speechcommands" in c["G20ARGS"]: subprocess.call([PY, "-c", "import torchaudio; torchaudio.datasets.SPEECHCOMMANDS('data/audio', download=True); print('ok')"])
    print("Pretrained models for G19 (vision, video, audio, multimodal geometry) ...", flush=True)
    subprocess.call([PY, "-c", "from transformers import AutoModel, AutoProcessor\n"
                     "for m in ['google/vit-base-patch16-224', 'facebook/dinov2-small', 'openai/clip-vit-base-patch32', 'facebook/timesformer-base-finetuned-k400', 'openai/whisper-tiny', 'laion/clap-htsat-unfused']:\n"
                     "    AutoModel.from_pretrained(m)\n    try: AutoProcessor.from_pretrained(m)\n    except Exception: pass\n    print('ok', m)"])
    print("Pretrained models for G16 (embedding geometry) ...", flush=True)
    subprocess.call([PY, "-c", "from transformers import AutoTokenizer, AutoModelForCausalLM\n"
                     "for m, r in [('gpt2', None), ('gpt2-medium', None), ('EleutherAI/pythia-160m', None), ('Qwen/Qwen2.5-0.5B', None)] + [('EleutherAI/pythia-160m', s) for s in ('step1000', 'step8000', 'step32000', 'step143000')]:\n"
                     "    kw = {'revision': r} if r else {}\n    AutoTokenizer.from_pretrained(m, **kw); AutoModelForCausalLM.from_pretrained(m, **kw); print('ok', m, r or '')"])
    print("Done. From now on you can run with --offline.")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="?", default=" ".join(TESTS_DEFAULT)); ap.add_argument("--profile", default="auto", choices=["auto", "cpu", "small", "colab", "full"])
    ap.add_argument("--gpus", default="0", help="GPU numbers to spread runs over, e.g. 0,1")
    ap.add_argument("--workers", type=int, default=0, help="CPU only: runs side by side (default: half the CPU cores)")
    ap.add_argument("--offline", action="store_true", help="never touch the internet (run --prefetch once first while online)")
    ap.add_argument("--prefetch", action="store_true", help="download the data and GPT-2 now, so later runs can be --offline")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pack", action="store_true", help="zip results/ (without the large .pt model files) into results.zip to send back")
    a = ap.parse_args(); os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if a.pack:
        import zipfile; n = 0
        with zipfile.ZipFile("results.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk("results"):
                for f in files:
                    if not f.endswith(".pt"): z.write(os.path.join(root, f)); n += 1
        print(f"results.zip: {n} files, {os.path.getsize('results.zip') / 2**20:.1f} MB"); return
    gb = gpu_memory_gb(); prof = a.profile
    if prof == "auto":
        prof = "cpu" if not gb else "small" if gb < 10 else "colab" if gb < 20 else "full"
        print(f"GPU memory {gb:.1f} GB -> profile '{prof}'" if gb else "No GPU found: running on the CPU with the small 'cpu' sizes (G3 left out).")
    c = profile_settings(prof)
    if a.prefetch: prefetch(c); return
    if gb: slots = [("gpu", g) for g in a.gpus.split(",")]
    else:
        n = a.workers or max(1, (os.cpu_count() or 2) // 2); slots = [("cpu", str(i)) for i in range(n)]
        threads = str(max(1, (os.cpu_count() or 2) // n)); print(f"CPU: {n} run(s) side by side, {threads} thread(s) each")
    os.makedirs("results", exist_ok=True); os.makedirs("logs", exist_ok=True)
    tests = a.tests.replace(",", " ").split(); failed = []
    for T in tests:
        jobs = list(jobs_for(T, c))
        if a.offline: jobs = [(n, argv + ["--local"] if n == "data" else argv + ["--offline"] if argv[0] == "modal_suite.py" else argv, d, g) for n, argv, d, g in jobs]
        if a.list:
            for n, argv, d, g in jobs: print(T, g, n, " ".join(argv))
            continue
        for grp in sorted({j[3] for j in jobs}):
            running = []
            for n, argv, done, g in (j for j in jobs if j[3] == grp):
                if is_done(done): continue
                kind, dev = slots[len(running) % len(slots)]
                env = dict(os.environ, PYTHONIOENCODING="utf-8", **(OFFLINE_ENV if a.offline else {}))
                if kind == "gpu": env.update(CUDA_VISIBLE_DEVICES=dev, HIP_VISIBLE_DEVICES=dev)   # HIP_: AMD ROCm
                else: env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
                print(f"[{time.strftime('%H:%M')}] {T} {n} on {kind.upper()} {dev}", flush=True)
                log = open(os.path.join("logs", f"{n}.log"), "w", encoding="utf-8")
                cmd = [PY] + argv if argv[0] == "-c" else [PY, "telemetry.py", n] + argv   # every run records its time, memory, steps, tokens, energy and cost
                running.append((n, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
                if len(running) == len(slots):
                    finish(running, failed); running = []
            finish(running, failed)
    if a.list: return
    subprocess.call([PY, "analyze_suite.py"]); subprocess.call([PY, "cost_report.py"])
    if failed:
        print(f"\n{len(failed)} run(s) failed; see logs/<name>.log: " + ", ".join(failed[:20]))
        print("Out of memory ('out of memory' in the log)? Re-run with --profile small. No internet? Run --prefetch once online, then --offline. Anything else: send the log.")
    print("Summary: results/SUITE_SUMMARY.md   Predictions: results/PREDICTIONS.md   Cost, speed, memory: results/COST_REPORT.md")

if __name__ == "__main__":
    main()
