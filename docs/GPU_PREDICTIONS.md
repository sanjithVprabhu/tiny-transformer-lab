# Predictions, observations to watch, and what each outcome teaches

Written on 2026-12-10, before any GPU run, from the CPU results. The point: a GPU run that only says "faster" or
"slower" teaches little; a run checked against a prediction written in advance, with the right quantities logged,
tells us whether our *explanation* was right. `python analyze_suite.py` checks the numbered predictions automatically
(`gpu/predictions.py` -> `results/PREDICTIONS.md`), with the probability we gave each one beforehand. If far fewer
come true than those probabilities imply, our intuition was overconfident; that is worth knowing before the next idea.

How to read a row: **Prediction** (with the numbered check, if any) - **Why we think so** - **Watch** (what the
scripts now log so the run can tell us why) - **If wrong, it means**.

## The new tests

### G21: frequency tuner on number tokens (`llm_numbers.py --arm tuner`, `physics_wave.py --arm tuner`)

| | |
| --- | --- |
| Prediction | P4 (70%): 16 learnable dials reach 99% at least 3x sooner than free on every seed at d 768. P5 (50%): no later than helix-init on most seeds. P6 (60%): learnable dials beat frozen random dials on fewer than half the seeds. P7 (70%): on a + b mod p a dial ends within 1% of a true period p/k. |
| Why | CPU: tuner 250-2000 steps vs free never; frozen random dials as fast on one seed of two (a bank of persistent waves seems to be the main thing); on mod p 26 of 32 runs had a dial within 1% of p/k. |
| Watch | `dial_traj` in each `final.json`: the dial periods at every evaluation. (1) Do the dials lock BEFORE the accuracy jump (they find the frequency, then the model uses it) or after (they follow what the network already learned)? (2) Do several dials collapse onto one value? On CPU that "synchronisation" went with failure in small nets (one frequency = a one-slit grating). (3) Where do the dials settle on the 0-520 number task: they have no p to lock to, so record the periods and see if they repeat across seeds. |
| If wrong | P4 fails at d 768: the gain was a small-model effect (bigger models learn numbers anyway). P6 fails the other way (learnable clearly better): tuning is real value, not just the wave bank, which makes the "tuner" story stronger. P7 fails: locking was a property of tiny nets. |

### G22: anti-training on numbers (`absurd_distill.py`)

| | |
| --- | --- |
| Prediction | P9 (70%): junk-only >= 2x right-answer training at equal steps, every seed. P10 (65%): also from a different starting point. P11 (75%): random token soup beats out-of-range sums and broken order by >= 30 points (coverage decides). P15 (70%): a junk student agrees more with the parent's real answers than a right-answer student. |
| Why | CPU: 91-94% vs 22-25%; same from a different start; soup 93.5%, ood 3%, swap 1.5%; softer real answers (temperature 4) did not help, so it is the inputs, not the softness. |
| Watch | each `curve` row is [step, test accuracy, agreement with the parent, weight distance to the parent]. (1) Does the junk student's accuracy rise smoothly or click like grokking? (2) From the SAME start, does the weight distance shrink (the student is becoming the parent: subliminal learning) or stay large (a different solution that computes the same thing)? From a DIFFERENT start a large distance with high agreement would mean the function, not the weights, is transferred. (3) At d 256 the parent is bigger: does the gap to right-answer training widen or close? |
| If wrong | P9 fails at scale: right-answer training simply catches up when the model is big enough, and the CPU effect was about a too-small model needing more information per example. P10 fails but P9 holds: it is subliminal learning (needs a shared start), already known. P11 fails: coverage is not the explanation; look at the parent's answer entropy instead (anti_probe). |

### G23: anti-training on English, and positions (`absurd_text.py`)

| | |
| --- | --- |
| Prediction | P12 (75%): junk-only stays worse than ordinary training even with the bigger parent (d 384, 20k steps). P13 (80%): RoPE positions at least as good as the tuner's. |
| Why | CPU: junk 1.81 vs 1.62 bits per byte; RoPE 1.39-1.42 vs tuner 1.47-1.50; RoPE with learnable frequencies 1.40-1.41. |
| Watch | `kl_to_parent` in each curve row: how close the student's predictions on real text get to the parent's. Junk students: does that KL keep falling (they are converging on the parent, just slowly) or stall (junk cannot reach some of the parent's knowledge)? The `pos_periods` of tuner runs: do learned position periods line up with word length (~5 bytes) or line length? |
| If wrong | P12 fails (junk beats ordinary training with a strong parent): the most valuable result in the repo, a data-free way to pass on language skill; replicate at once with a second dataset. P13 fails: learnable frequencies are worth a paper on their own. |

### G24: the shape of wrongness (`anti_probe.py`, `--pcs`, `--arm conlang`)

| | |
| --- | --- |
| Prediction | P14 (70%): the top 64 noise modes keep >= 90% of full junk transfer, the top 4 keep < 30%. A made-up language still does not transfer (no number; check by eye). |
| Why | CPU: numbers 6% / 77% / 91% for 4 / 16 / 64 modes (all: 91%); text 3.90 / 2.59 / 1.84 vs 1.81. |
| Watch | `G24_ANTI_PROBE.md`: re-run the coverage vs dimension correlation with the bigger parents. If low-dimensional wrongness starts to track transfer on numbers too, Sanjith's "small plane" explanation gains ground. |
| If wrong | Modes needed grow with model size (64 no longer enough): the wrongness signal scales with the model, which is itself a finding about how much a model's mistakes encode. |

### G25: what the noise modes encode

| | |
| --- | --- |
| Prediction | P17 (70%): at least 3 of the top 16 number modes are readable (parity, mod 5, mod 10). P18 (60%): removing the 8 clock modes hurts more than removing 8 size-matched non-clock modes. |
| Why | CPU: 4 / 5 readable (P17 confirmed). P18 was refuted on CPU (clocks 56% / 68% vs matched 50% / 63%), so 60% is our prior that a bigger parent changes this. |
| Watch | `G25_MODE_INTERP.md`: does the largest, unlabelled mode get a label at GPU size (it may be a "size band" or a carry pattern)? Do text modes become more linguistic (word boundaries, syllables) with a stronger parent? |
| If wrong | P18 holds at scale: readable modes start to matter more than their size as models grow, which would make mode-reading a practical interpretability tool. |

### G20 / G19: across modalities

| | |
| --- | --- |
| Prediction | P8 (70%): no single arm (sphere, adaptive, power-of-two) wins in 3 of the 5 modalities. Sphere keeps helping text. |
| Why | CPU: sphere text 2.27 vs 2.81; the other offline modalities were too easy to tell apart. |
| Watch | `G19_MULTIMODAL_GEOMETRY.md` for G20's own models: do image positions become a 2-D grid and video positions a time x space grid at GPU size, as in ViT / TimeSformer (G19 pretrained)? Does adaptive collapse keep a number of waves that matches the grid size? |
| If wrong | One arm wins across modalities: a general trick, far more valuable than any task-specific one. |

## The earlier tests

| Test | Prediction | Why | Watch | If wrong |
| --- | --- | --- | --- | --- |
| G2 data mixing at scale | P1 (40%): hybrid still >= 15% fewer steps than uniform | CPU 26% fewer, 5/5 seeds, but gone on real text | which skill finishes last under each arm; whether plateaus get shorter or fewer | holds: the strongest practical result in the repo (data choice is where training budgets go) |
| G1 mixing on real text | 20%: no arm reaches uniform's loss 15% sooner | the CPU gain disappeared on real text | per-domain loss curves: is any domain ever "finished" early enough for mixing to matter? | holds: mixing works on real data, a direct cost saving |
| G3 merging | 55%: attention-only beats MLP-only by >= 5 points; neuron mixing beats random | CPU 5/5 on per-neuron mixing; attention as a shared reader | the per-skill drop when each layer type is knocked out | fails: the shared-reader picture was a small-model artefact |
| G4-G7 complex numbers | 45%: complex blocks <= 0.67x steps on cyclic tasks; 80%: no gain on plain addition | about 3x on mod 59, none in the transformer on worked addition | whether complex models learn the same frequencies as real ones (G14 geometry) | holds on cyclic: worth trying on dates and times in a real model |
| G8-G10 cheap weights | 65%: shift-only complex within 1.5x of float on cyclic tasks; 25%: beats its real rival on real text every seed | CPU: as fast as float on mod 97, 1.4x slower on plain addition | packed size and the G18 check that weights really stay in their cheap set | holds on text: the hardware angle (multiplier-free chips) becomes real |
| G11 loss surface | descriptive: the plateau is a saddle (a negative curvature direction early, gone after the click) | CPU curvature probes | top curvature and trace over training | no saddle: the plateau is a flat region, so different speed-up ideas apply |
| G12-G15 waves | P2 (85%): collapse onto measured waves at step 100 beats free on every seed | CPU 600-700 vs 3300-4900 | which waves win, and when (`band_log`, `kept_freqs`) | fails: early collapse only helps tiny models |
| G16 pretrained LLMs | descriptive: the period-10 number feature appears in Pythia between checkpoints 8k and 32k | spectral bias: slow waves first | numbers' periodic spikes per Pythia checkpoint | appears at 1k already: numbers are learned early, not late |
| G17 helix numbers | P3 (90%): helix-init beats free on every seed | CPU 500 vs never | pretrained (GPT-2 rows) vs helix-init: is a hand-built helix as good as real pretraining? | fails: at d 768 numbers are easy from scratch |
| G18 inference | descriptive | | packed MB vs fp32 MB for every saved model; weights verified cheap after export | |

## Cost, speed and memory (every run)

Every job started by `run_suite.py` goes through `gpu/telemetry.py`, which records wall time, optimizer steps per
second, training tokens (and samples) per second, peak GPU memory (PyTorch's own count) and peak CPU memory, GPU
utilisation, power and energy (sampled from nvidia-smi / rocm-smi every 2 s), the rented cost ($/GPU-hour, from a table
of common cloud prices or `TTL_GPU_PRICE`) and the electricity cost (`TTL_KWH_PRICE`, default $0.12 per kWh).
`cost_report.py` (run at the end of the suite) adds it up per test and per run in `results/COST_REPORT.md`, next to the
G18 inference table (accuracy, bits per byte, parameters, fp32 vs packed size, batch-1 latency, batch-256 throughput,
generation tokens per second, peak inference memory). The G22 and G23 students are now saved, so G18 covers them too.

| What to look at | Why |
| --- | --- |
| Steps to target x seconds per step, per arm | the real speed-up: an arm that needs fewer steps but is slower per step may not save anything |
| Peak GPU memory per arm | the tuner, sphere and collapse add almost no memory; anti-training needs the parent in memory too (about 2x) |
| Cost per percentage point (rented $ / final accuracy) | what a lab would pay for the same result |
| P16 (85%): tuner latency within 10% of the free model | the tuner adds 2 x J x d numbers to the embedding, so inference should cost the same |
| Anti-training's hidden cost | the parent runs a forward pass on every student batch: compare G22 / G23 cost per run with ordinary training, not only steps |

## Habits for reading the results

1. Before opening `SUITE_SUMMARY.md`, open `PREDICTIONS.md`: confirmed / refuted first, numbers second.
2. A result counts only if it holds on most seeds; one seed is a hint.
3. For every surprise, look at the logged diagnostic in that row's **Watch** column before deciding what it means.
4. Write the next prediction (and its probability) before the next run.
