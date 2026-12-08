# Publishing plan for the Tiny Transformer Lab experiments

Status: December 2026. All numbers below come from result files in `cpu_lab/` (and `cpu_lab/mix7_runs/`, `cpu_lab/text_runs/`).
Rule for everything we publish: every number links to a result file and a script; every claim carries its caveat; prior work is named.

---

## 1. Article inventory

### (A) "Why training is slow: a tiny transformer's training path is one-dimensional"
**Thesis.** On a 22,624-parameter transformer (and a 168k one), the whole SFT training path lies almost on one straight direction; the
model walks steadily along a shallow axis buried under stiff, wasted directions; the famous "plateau then jump" is a threshold being
crossed, not a sudden event; and once the axis is known the task costs ~3 bits and 3 examples. Nearly all of training's cost is
*finding the direction*, and no cheap local signal reveals it early.

**Numbers.**
- 1 direction = 94.3% of the path, 2 = 98.5% (small, `axes_pca.json`); 94.6% / 98.5% at 168k params (`exp_deep_C4b.json`); 7-skill path 94.5% / 98% (`mix7_pca.json` — uncentred PCA).
- Train only along the run's own axes: 1 axis 77%, 2 axes 98%; 1,000 *random* axes only ~3% (`exp_axes.json`).
- Accuracy along the axis is a logistic curve, R^2 0.96 (k = 45, t0 = 0.82), log-loss a smooth polynomial R^2 0.95 (`exp_h_lin.json`).
- Butterfly tracking: 55% of the way by step 95, 85% by 245 while accuracy is still ~0; force along the axis 0.01-0.03; curvature along it +0.04 to +0.19, no amplifier (`exp_butterfly_track.json`).
- Plateau has a negative-curvature direction (lowest eigenvalue -1 to -4) until the jump, then 0 (`exp_A1.json`); gradient-noise scale 8-35 < batch 64 -> shape-limited, not noise-limited.
- Information: only axis 1 needs precision: -6.69 inside a 0.67-wide window = ~3.3 bits (`exp_hyp_H3.json`); 5 axes + 3 new problems -> 97-98.5% (`exp_hyp_H3.json`, `exp_deep_C2.json`); 168k model 1 axis + 3 problems -> 100% (`exp_deep_C4_few.json`); full model on 30 problems 1.5% (`exp_deep_C2.json`).
- Early signals that do NOT point at the remaining path: Newton direction <= 0.24 cosine, gradient 0.15, stiffest Hessian direction 0.01 (`exp_deep_A.json`); early PCA axes stall at 1-57% (`exp_axes_early.json`, `exp_axes_late.json`); extrapolation raises loss (`exp_extrapolate.json`).
- Map of the 2-axis plane: accuracy 7% at 0.875 of the way, 98% at 1.0, 82% at 1.125 (`exp_deep_E1.json`).

**Caveats.** Toy task (2-digit addition with worked reasoning), tiny models, AdamW from one pretrained snapshot; "axes" come from a
finished run (circular for speed-up purposes); PCA is uncentred (top component is dominated by the net displacement); 1-3 seeds for
several sub-results.

**Prior work to name.** Intrinsic dimension (Li et al. 2018, "Measuring the Intrinsic Dimension of Objective Landscapes");
fine-tuning intrinsic dimension (Aghajanyan et al. 2020); low-dimensional trajectory hypothesis / DLDR (Li et al. 2022);
"Gradient descent happens in a tiny subspace" (Gur-Ari et al. 2018) and later rebuttals of training *only* in that subspace;
task vectors (Ilharco et al. 2023); edge of stability (Cohen et al. 2021); saddle points in high dimensions (Dauphin et al. 2014).

**Charts.** (1) accuracy + lowest eigenvalue vs step (`exp_A1.json`); (2) position along axis vs step with accuracy overlay
(`exp_butterfly_track.json`); (3) accuracy-vs-number-of-axes, own vs random (`exp_axes.json`); (4) 2-axis heatmap of accuracy with
the training path drawn on it (`exp_deep_E1.json`); (5) accuracy-vs-examples with 5 axes vs full model (`exp_deep_C2.json`).

**Length / audience / novelty.** 2,500-3,500 words; ML engineers and science-of-DL readers; *known-but-clean-measurement* (the
3-bit accounting and the "threshold, not jump" framing are the freshest parts).

---

### (B) "Feed what's unlearned *and* still learnable: adaptive data mixing cuts steps ~25% on skill mixtures — and fails on real text"
**Thesis.** Re-weighting each data flavour every 25 steps from its held-out loss (and how fast that loss is falling) reaches 90% on
all skills ~25% sooner than a uniform mix, consistently across seeds and two model sizes. But plain loss-based mixing is fooled by
unlearnable data (it feeds noise 71% of the time) and on continuous text domains no rule tested beats uniform; a progress gate fixes
noise but is fooled by redundant text. The GPU follow-up tests a reference-model ("excess loss") fix.

**Numbers.**
- 4 skills, 168k model, 3 seeds: uniform 800 (750-900) vs loss-based 600 (550-600) vs hybrid 625; learning-progress alone 750 (`exp_flavours_big.json`, `exp_flavours_big2.json`).
- 4 skills, small model, 4 seeds: hardest skill 76-88% vs 58-66% uniform, no overlap (`exp_flavours2.json`).
- 7 skills, 168k model, 5 seeds, steps until all >= 90%: uniform 1450-1800 (mean 1600); hybrid 1100-1350 (mean 1190, -26%, paired t p = 0.0002, every seed faster); gated mean 1240 (p = 0.0025); hybrid vs gated p = 0.45 (`mix7_runs/`, `mix7_main.json`, `mix7_seeds.json`).
- Temperature T = 0.5 / 1 / 2 (2 seeds): 1250 / 1350 / 1225; per-example hard selection 1050 steps but ~2x compute per step (`mix7_main.json`).
- Higher LR (4e-3) did not help or stack: uniform 1650, hybrid 1250, gated 1400 (`mix7_stack.json`).
- With an unlearnable random-label flavour: uniform 1725, loss 1725 (71% of batches on noise), hybrid 1550 (63-67% on noise), gated 1400 (3% on noise), hybrid-gated 1350 (`mix7_noise.json`).
- Real text (prose/code/maths + noise + repeated paragraph, char-level, 3 seeds): loss and hybrid ~41% on noise and end worse (1.59-1.60 vs uniform 1.56-1.60); gated reaches loss 1.75 in 450-500 vs 600-700 steps but ends no better (1.58-1.63), 27% on the repeated paragraph early, maths cut to 3% later (`text_summary.json`, `text_runs/`).

**Caveats.** Synthetic skills; small models; steps not wall-clock (overheads counted only roughly: loss checks ~2-8% extra forward passes); 2-5 seeds; text result is CPU-scale; the GPU excess-loss arm is a simplified DoReMi (static reference losses, no group-DRO proxy).

**Prior work to name.** DoReMi (Xie et al. 2023); Data Mixing Laws (Ye et al. 2024); RHO-loss / prioritized training on learnable, worth-learning, not-yet-learnt points (Mindermann et al. 2022); automated curriculum by learning progress (Graves et al. 2017); online data mixing / bandit approaches; data pruning beyond power laws (Sorscher et al. 2022).

**Charts.** (1) per-seed paired dot plot of steps, uniform vs hybrid vs gated (`mix7_runs/`); (2) mixing weights over training for one seed (`mix7_runs/*` logs); (3) bar chart "share of batches on noise" per rule (`mix7_noise.json`); (4) real-text loss curves per rule (`text_runs/`); (5) after GPU runs: the same at 11M / 85M (`gpu/results/`).

**Length / audience / novelty.** 2,000-3,000 words; practitioners training multi-skill or multi-domain models; *known family, clean
controlled measurement with an honest failure mode*. Could become *possibly new* only if the GPU excess-loss / gated variant holds on
real data and is compared fairly against DoReMi.

---

### (C) "My optimizer trick was a learning-rate in disguise: a story about controls"
**Thesis.** "Teleporting" along exact weight symmetries to the steepest-gradient point cut steps 362 -> 212 (10/10 seeds). Controls
showed why: under AdamW, rescaling a block by s is identical to giving it learning rate lr/s. The rule survived as a per-block
step-size heuristic (+15% over the best global LR) — then failed three times on a 7x bigger model.

**Numbers.** Baseline 362, steepest teleport 212, LR-matched without teleport 225, random rescaling 350, flattest 525 (`exp_suite.json`, `exp_controls.json`); SGD at tuned LR: teleport fails (`exp_sgd_detail.json`); best global LR 4e-3: 250; teleport + 4e-3: 225 (no stacking); bigger model: tie at 150 with tuned AdamW and muP, LAMB 250-450 (`bench_big.json`); hurts with 4 skills on the bigger model (650 vs 600, 875 vs 800) (`exp_flavours_big*.json`).

**Caveats.** Single task, small models; the bigger-model benchmark had coarse evaluation (every 50 steps).

**Prior work.** Symmetry teleportation (Zhao et al. 2022); scale invariance of Adam; LARS/LAMB (You et al. 2017/2019); muP (Yang et al. 2021); Muon / Shampoo / SOAP.

**Charts.** Steps-to-90% for steepest / LR-matched / random / flattest (`exp_controls.json`); loss after 40 steps teleport vs LR-matched vs baseline.

**Length / audience / novelty.** 1,200-1,800 words; anyone doing optimizer research; *known mechanism*, valuable as a methods story.

---

### (D) "Can a model predict a task's direction before training? Measuring how precise it must be"
**Thesis.** On a family of 99 related tasks, a tiny ridge 'hypernetwork' from the task's digits predicts a new task's weight update
well enough for 43-46% zero-shot accuracy and a 3.7x warm-start speed-up; but the required precision is ~0.9 cosine along the
directions that separate neighbouring tasks, and predictors that only see examples get nothing.

**Numbers.** Task-code predictor cosine 0.68, zero-shot 43% (46% scaled x1.2); mean / nearest / 5-shot-gradient predictors 0-5%; full
training on 5 examples 6% (`exp_hyper.json`, `exp_hyper2.json`). Learning curve 10/20/40/70 tasks: 8/24/34/43% (`exp_hyper2.json`).
Warm start: 55 steps from pretrained, 35 from mean direction, 30 from nearest, 15 from prediction, every task faster
(`exp_hyper2.json`, `exp_hyper2_controls.json`). Noise ceiling: same task, other data order: cosine 0.89, both 100%. Precision test:
random error tolerated to cosine 0.9 (99%), error toward neighbouring tasks needs ~0.95 (`exp_predict_precision.json`). Additive
ceiling 0.80 (`exp_proper_P2.json`). Example-only predictors (gradient, inner loop, kernels, two-stage) never beat the mean
(`exp_proper_P1.json`, `exp_proper_P1b.json`). Irregular family on the bigger model: additive code 6%, with interactions 22%
(ceilings 0.63 vs 0.86); warm-start gain equals the mean direction's (`exp_big_family*.json`).

**Caveats.** Toy task families; ridge predictors only; training 70 tasks costs more than the steps saved unless amortised.

**Prior work.** Hypernetworks (Ha et al. 2016); learned optimizers (Andrychowicz et al. 2016; VeLO, Metz et al. 2022); MAML (Finn et al. 2017); task vectors / task arithmetic (Ilharco et al. 2023); model merging.

**Charts.** Precision curve (random vs structured error) (`exp_predict_precision.json`); learning curve; warm-start step distributions.

**Length / audience / novelty.** 1,800-2,500 words; meta-learning readers; *known-but-clean-measurement*; the precision/ceiling
methodology is the most reusable part.

---

### (E) "Twelve ways I tried to make training faster that didn't work (with numbers)"
**Thesis.** A negative-results compendium: what failed, by how much, and why.

**Items and files.** Saddle push along negative curvature: 362 = 362 steps at 2x compute (`exp_saddle.json`); random weight kicks: no gain or worse (`exp_butterfly_noise.json`); Grokfast-style slow-gradient amplification: worse (`exp_slowaxis.json`); longer momentum beta1 0.95/0.98: worse or fails (`exp_deep_B3.json`); Newton-CG 120 steps ~1% (`exp_deep_B1.json`); Muon on 32x32 matrices: 300 vs 250 (`exp_suite.json`); per-block extrapolation (`exp_hyp_H12.json`); rank-1/2/4 per-matrix updates -> 0% (`exp_hyp_H12.json`); layer-local / greedy training 6-35% / 2-10% vs 93-98% (`exp_h_layer.json`); task-vector addition in a tiny model: 0% on every skill (`exp_h_inter.json`); flavour-interaction scheduling (`exp_flavour_big_*.json`); distillation from a near-deterministic teacher (`exp_D2_acc.json`); linear surrogate of the whole network 71% vs 99.98% (`exp_h_lin.json`).

**Caveats.** Each tested at small scale with limited tuning; "didn't work here" not "never works".

**Length / audience / novelty.** 2,000 words, listicle with a table; broad ML audience; *known*, but negative results are rarely published — good for credibility.

---

### (F) "I built a transformer from scratch in NumPy — and a microscope to click on every neuron"
**Thesis.** Educational: a complete Llama-style transformer (RMSNorm, RoPE, multi-head causal attention, SwiGLU, BPE, AdamW, SFT
with loss masking, GRPO RL, KV cache) with hand-written backprop verified by finite differences, plus a web explorer showing every
neuron's forward and backward equation with real numbers.

**Numbers.** Gradient check worst relative error 5.4e-9; KV cache vs full pass 1.6e-15 (`test_model.py`); JS engine matches Python
to ~1e-14; addition accuracy 2.5% -> 93.5% (SFT) -> 99.5% (RL) (`train_log.json`); explorer: 407,616 equation checks, 0 errors.

**Caveats.** Tiny model and synthetic task by design.

**Length / audience / novelty.** 2,500 words + live explorer link; learners and educators; *known content, high practical value*;
likely the most shared piece. A good first post.

---

### (G) Paper options
- **G1 (preferred): "Adaptive data mixing needs a learnability signal: controlled evidence from skill mixtures and text domains."**
  Needs GPU results: `gpu/run_all.sh small 5000 "0 1 2 3 4"` and `medium 20000 "0 1 2"`, all five arms incl. `excess`; plus at least one
  standard baseline implementation (DoReMi-style proxy reweighting or online data mixing) and wall-clock/compute accounting.
  Venue: TMLR or an ICLR/ICML 2027 data-centric / efficiency workshop.
- **G2: "Training paths of small transformers are nearly one-dimensional: an information budget of fine-tuning."**
  Combines (A) with the axis-transfer results; needs replication on a real pretrained model (e.g. a ~100M open model fine-tuned on a
  few tasks) before it is more than a note. Venue: a science-of-deep-learning workshop.
- Combining (A)+(B) into one paper is not recommended: two separate stories, each clearer alone.

---

## 2. Venues (checked December 2026)

| Venue | Cost | Review | Best for | Notes |
|---|---|---|---|---|
| GitHub repo + GitHub Pages | Free | None | All (home of code, results, and a blog) | Already live: github.com/sanjithVprabhu/tiny-transformer-lab |
| Substack | Free | None | A, B, C, D, E, F | Builds an email list of readers |
| Hugging Face community blog | Personal publishing needs PRO or a Team/Enterprise org ([docs](https://huggingface.co/docs/hub/main/blog-articles)) | No pre-review; low-quality / LLM-written posts hidden | F, B | Not free for a personal account |
| X thread | Free | None | Every article | 6-10 posts, one chart per key claim, link last |
| Reddit r/MachineLearning | Free | Moderated | B, A (as [R]); F, E (as [P]) | Title tags [R]/[P]/[D]/[N]; blogs and projects usually belong in the weekly self-promotion thread unless genuinely substantive ([summary of rules](https://aiexpert.network/r-machinelearning/), check the sidebar) |
| Reddit r/LearnMachineLearning | Free | Moderated | F | Beginner-friendly educational content |
| Hacker News ("Show HN") | Free | None | F | For things you built; link the explorer |
| Zenodo | Free, DOI | None | G1/G2 drafts, technical reports | Citable, permanent ([quick start](https://help.zenodo.org/docs/get-started/quickstart)) |
| arXiv (cs.LG) | Free | Moderation | G1, G2 | Since 21 Jan 2026 a first-time submitter needs a personal endorsement from an established author in the category; an institutional email alone no longer qualifies ([arXiv blog](https://blog.arxiv.org/2026)). Path: publish code + write-ups first, then ask a researcher who knows the work to endorse |
| TMLR | No fee mentioned on the FAQ (verify in the author guide) | Double-blind, rolling, ~9 weeks target; LLM use must be disclosed; surveys no longer accepted ([FAQ](https://jmlr.org/tmlr/faq.html)) | G1 | Submit via OpenReview; good fit for careful empirical work |
| ICLR 2027 workshops | Workshop papers usually free to submit | Light peer review | G1, G2 | Workshops in San Francisco after the main conference; suggested workshop paper deadline 1 Feb 2027 ([call](https://iclr.cc/Conferences/2027/CallForWorkshops)); look for efficiency, data-centric, or science-of-DL workshops when the list is out |
| ICML 2027 (main) | Registration needed if accepted | Full review | G1 only with strong GPU results | Abstracts 14 Jan 2027, papers 22 Jan 2027 (AoE), Rio de Janeiro, 31 Jul - 6 Aug 2027 ([mldeadlines](https://mldeadlines.com/conference/icml-2027/)); too early for us. ICML 2027 workshops (deadlines typically ~late May) are the realistic target |
| NeurIPS 2027 | Registration needed if accepted | Full review | G1 if GPU results are strong | Estimated: abstracts 14 May 2027, papers 21 May 2027, in Europe (projection, not official) ([OpenCurious](https://www.opencurious.com/ai-conference-deadlines/neurips-2027)); NeurIPS workshops ~late Aug/Sep |
| LessWrong / Alignment Forum | Free | None | Not a fit | Only relevant for safety/interpretability angles |

---

## 3. Sequence, calendar, packaging

| When | What | Packaging |
|---|---|---|
| Week 1 (mid-Dec 2026) | **F**: from-scratch transformer + explorer | Substack post, X thread with explorer GIF, Show HN, r/LearnMachineLearning; [P] on r/MachineLearning only via the self-promotion thread |
| Week 2-3 | **A**: why training is slow | Substack, X thread (charts 1-4), r/MachineLearning [R] if substantive enough, otherwise self-promotion thread |
| Week 3-4 | **C** + **E** | C as a short methods story; E as a table-driven post; X threads |
| Jan 2027 (GPU runs in parallel) | Friend runs `gpu/run_all.sh small` (5 seeds) then `medium` (3 seeds) | Results pushed to `gpu/results/`; analyse with `analyze.py` |
| Late Jan 2027 | **B** with GPU results | Substack, X, r/MachineLearning [R]; Zenodo technical report with DOI |
| Feb 2027 | **D** | Substack, X |
| Feb-May 2027 | **G1** paper | ICLR 2027 workshop (if a fitting one exists, ~1 Feb) or ICML 2027 workshops (~May) and/or TMLR; arXiv once endorsed |

**GPU results needed before G1:** five arms x >= 5 seeds at ~11M; >= 3 seeds at ~85M; the `excess` arm; a fairer DoReMi baseline
(proxy model + group DRO weights); wall-clock and FLOPs including overheads; at least two dataset mixtures (current one plus one with
natural near-duplicates, e.g. a deduplicated vs non-deduplicated web split).

**Checklist for a credible independent submission**
- Public code with one command per figure; pinned versions; seeds listed; raw logs released.
- Every comparison paired by seed, with mean, spread and a test; no cherry-picked seeds.
- Baselines tuned with the same budget as the method (learning rate at minimum).
- Controls that rule out the obvious alternative explanation (as in story C).
- Compute accounting: steps *and* wall-clock / FLOPs including overheads.
- A limitations section that states scale, task synthetic-ness, and failure modes (e.g. the text result).
- Related-work section naming DoReMi, data mixing laws, RHO-loss, learning-progress curricula, task vectors, intrinsic dimension, low-dimensional trajectory hypothesis, Grokfast, symmetry teleportation, learned optimizers.
- LLM-assistance disclosure where the venue requires it (TMLR does).
- Clear statement of novelty: what is new vs. a clean re-measurement of a known effect.
