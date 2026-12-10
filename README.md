# Tiny Transformer Lab

Research notebook-in-code: a complete transformer built from scratch (NumPy, no autograd), a neuron-level explorer,
and ~40 experiments on **why training is slow and how to need fewer steps**. Plus a GPU-ready PyTorch experiment
that takes the most solid result (adaptive data mixing) to real text at scale.

```
cpu_lab/    the NumPy transformer, every experiment script, model snapshots, and every result file (JSON)
gpu/        PyTorch data-mixing experiment for GPUs: data prep, training, live monitor, analysis
explorer/   static web page: click any neuron, see its forward/backward equation with real numbers
```

---

## Part 1 — GPU experiment (for the GPU runner)

**Question.** When a model trains on several kinds of data at once, does choosing *what to train on next* (from each
domain's held-out loss) reach a target loss in fewer steps than a uniform mix? And does a reference model
("excess loss", as in DoReMi) fix the failure seen on CPU, where raw loss chases unlearnable noise?

**Data domains:** prose, code, maths (the target), plus random-byte noise (unlearnable) and one paragraph repeated
forever (learnable, then useless). Byte-level, so no tokenizer.

**Arms:** `uniform`, `loss`, `hybrid`, `gated`, `excess` (+ a short `ref` run that `excess` needs).

### Setup
```bash
cd gpu
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py            # downloads wikitext-103, codeparrot-clean-valid, gsm8k (Hugging Face)
# no internet / quick check instead:  python prepare_data.py --local
```

### Smoke test (2 minutes, CPU or GPU)
```bash
python mix_text.py --arm uniform --size tiny --steps 60 --eval_every 20 --ctx 128 --batch 16
```

### Full runs
```bash
bash run_all.sh small 5000 "0 1 2"          # ~11M params, 16 runs (1 ref + 5 arms x 3 seeds)
GPUS="0 1 2 3" bash run_all.sh medium 20000 "0 1 2"   # ~85M params, spread over 4 GPUs
```
Runs that already have `final.json` are skipped, so it is safe to re-run after an interruption.
Rough cost: `small` ~10-20 min per run on one modern GPU; `medium` a few hours per run.

### Monitor
```bash
python monitor.py                  # live table: step, target loss, each domain's loss, current data mix
tail -f logs/small_gated_s0.log    # one run's console
```
Each run writes `results/<size>_<arm>_s<seed>/metrics.jsonl` (one line per evaluation) and `final.json` when done.

### Analyse and share
```bash
python analyze.py --size small     # -> results/summary_small.md (+ curves_small.png if matplotlib is installed)
git add results/ && git commit -m "results: small, 3 seeds" && git push
```
Please push `results/` (small JSON files) and `logs/`. Do not push `data/`.

**What to look at:** steps to each threshold and final target loss per arm, paired against `uniform` by seed; and the
mix column: an arm that puts a large share on `noise` or `repeat` is being fooled.

---

## Part 2 — What the CPU lab found (cpu_lab/)

Requirements: `pip install numpy scipy`. Run any script from inside `cpu_lab/` (they read/write files there).

| Question | Script | Result file | Headline |
|---|---|---|---|
| Is the model correct? | `test_model.py` | — | finite-difference gradient check ~5e-9, KV cache = full pass |
| Train the model (pretrain -> SFT -> RL) | `train.py 3000 400 300 1000 2e-4` | `train_log.json` | addition accuracy 2.5% -> 93.5% -> 99.5% |
| Landscape: forces, symmetries, curvature | `probe_landscape.py` | `landscape_probe.json` | exact symmetries are flat (curvature ~1e-4 vs 36 top) |
| Data flavours, staying near, conserved quantities | `probe_flavours.py` | `flavour_probe.json` | learned flavours lose their force; RL moved 1.8% |
| Plateau then jump (slow motion) | `exp_A1_B2.py` | `exp_A1.json` | plateau = saddle; not noise-limited |
| LR / freezing / Muon / teleport / mixing / distillation | `exp_suite.py` | `exp_suite.json` | teleport 212 vs 362 steps |
| Why teleport worked | `exp_controls.py`, `exp_sgd_detail.py` | `exp_controls.json` | it is per-block learning rates under AdamW |
| Saddle escape | `exp_saddle.py` | `exp_saddle.json` | no gain |
| Path dimension, axes | `exp_axes.py`, `exp_axes_early.py` | `axes_pca.json`, `exp_axes.json` | 1 direction = 94% of the path; 2 axes -> 98% acc |
| Butterfly / noise / transfer | `exp_butterfly.py`, `exp_slowaxis.py` | `exp_butterfly_*.json`, `exp_axes_transfer.json` | steady walk on a shallow axis; axes transfer to new data, not tasks |
| Deep round (Newton, momentum, data efficiency, map) | `exp_deep.py`, `exp_deep_big*.py` | `exp_deep_*.json` | 5 axes + 3 examples -> 97-98%; big model 1 axis + 3 examples -> 100% |
| User hypotheses (linear, block, info, intersection) | `exp_hyp.py`, `exp_h_*.py` | `exp_hyp_*.json`, `exp_h_*.json` | ~3.3 bits per task; layer-local and task-sum fail |
| Predict a task's direction | `exp_predict*.py`, `exp_hyper*.py`, `exp_proper_small.py`, `exp_big_family.py` | `exp_hyper*.json`, ... | 43-46% zero-shot; warm start 55 -> 15 steps; fails on irregular families |
| Data mixing, 4 skills | `exp_flavours2.py`, `exp_flavours_big*.py` | `exp_flavours*.json` | loss-based: 600 vs 800 steps |
| Data mixing, 7 skills, 5 seeds | `exp_mix7.py` | `mix7_runs/`, `mix7_*.json` | hybrid -26% steps (p = 0.0002); fooled by noise unless gated |
| Data mixing, real text (CPU) | `exp_text.py` | `text_runs/`, `text_summary.json` | no gain: the motivation for the GPU experiment |

Snapshots: `snap_0..3_*.npz` (small model stages), `snap_big_*.npz` (168k-param model). Large regenerable caches
(per-task directions) are not included; the scripts that need them recreate them.

## Part 3 — Explorer
Open `explorer/index.html` through any static server (`python -m http.server` inside `explorer/`, then visit
http://localhost:8000). Pick a problem and a stage, click any neuron, switch forward/backward, or use
"Work it out" to practise each calculation.


## GPU test suite

The hypotheses still worth testing at scale, with exact conditions and kill criteria, are in [docs/GPU_TEST_PLAN.md](docs/GPU_TEST_PLAN.md). Run them with `cd gpu && bash run_suite.sh` or, on free Colab, with [gpu/colab_suite.ipynb](gpu/colab_suite.ipynb). There are twenty-four tests, G1-G24 (large-language-model tests run first): data mixing (G1, G2), merging (G3), complex numbers (G4-G7), cheap shift/swap weights (G8 small network, G9 transformer, G10 real text) the loss-surface shape (G11), physics / wave-function constraints (G12, G13, G15), embedding geometry (G14, G16, G19), LLM-style number embeddings and adaptive collapse (G17), an inference benchmark (G18), the same experiments across text, image, video, audio and omni models (G20), combinations and the self-tuning "frequency tuner" embedding (G21), and anti-training: learning a parent model's skill from its answers on nonsense, on numbers (G22) and English sentences (G23), with the shape of its wrongness (G24). The plan's run order puts the most decision-changing ones first. CPU findings for G15-G24 (what held, what did not, novelty): [docs/FINDINGS_G19_G24.md](docs/FINDINGS_G19_G24.md). Predictions written before the GPU runs, and what to watch in each: [docs/GPU_PREDICTIONS.md](docs/GPU_PREDICTIONS.md); `analyze_suite.py` checks them automatically (`results/PREDICTIONS.md`). On a home gaming GPU (Windows or Linux), see [docs/HOME_GPU_SETUP.md](docs/HOME_GPU_SETUP.md).
