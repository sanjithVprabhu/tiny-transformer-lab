# CPU-lab results, December 2026

All runs are in `cpu_lab/`: each script has a docstring with the setup; result JSONs sit beside it.
"Steps to 90%" is the first evaluation at or above 90% accuracy on unseen problems.

## Backprop ingredients and loss shapes (`bp_round.py`)
SFT from pretrained, 5 seeds. Plain backprop: median 325 steps (975 compute units, forward = 1, backward = 2).
- Lazy gradients, reuse each twice: 4/5 seeds hit, ~30% less compute, one seed collapsed. Reuse 4x: 0/5.
- 1-bit / 4-bit gradients: 4/5 and 3/5, slower (they save memory, not compute).
- Sparse backward (top 30% / 10%), feedback alignment, residual-only backward: 0/5.
- Loss shape: focal ties cross-entropy; squared error and margin hinge 0/5 (their signal vanishes when the model is badly wrong).

## Every weight's path (`exp_weights.py`, `an_weights.py`, `exp_forecast.py`)
- Weights settle collectively: about half lock in during the ~50 steps where accuracy jumps (also at constant LR).
- 40-47% come close, leave and return; ~28% overshoot by >10%. The output layer settles first and rarely wanders.
- Settle time is unrelated to per-weight curvature. ~42% of weights end on negative diagonal curvature.
- The path is low-dimensional (85% in one direction) but a linear (DMD/Koopman) model fitted before the jump cannot forecast it: forecasts land 2-7x further from the true future than not moving.

## Step-size controllers (`exp_lrctl.py`)
Best plain AdamW learning rate (8e-3, median 275 steps) beat a per-weight sign rule (fails), a per-tensor rule (1/5) and an RL bandit (425, same as its base LR).

## Predicting the click (`exp_click.py`)
12 runs at 4 learning rates: LR explains 67% of when accuracy jumps (steps ~ lr^-0.3). No early signal predicts the rest.

## Skill models (`exp_skills.py`, `an_skills.py`, `exp_coef.py`)
Bigger model (168k params), 7 skills, one all-skill model and 7 single-skill models per seed.
- Single-skill models score 0% on every other skill.
- Two addition models from different seeds are linearly connected (addition 97.5-100% along the line). Addition model to all-skill model: addition drops to 0-7.5% at the midpoint.
- Adding, averaging or TIES-merging the 7 single-skill updates: 0-7.5% on every skill. One skill's update raises another skill's loss 10-100x more than a random change of the same size.
- Learned mixing (train only the mixing coefficients): per tensor (273 numbers) 0%; per neuron (20.6k numbers) all 7 skills >= 90% at 1400-1500 steps (normal training: 1600). Same knobs on random directions: two hardest skills stuck at 35-63%.
- Per-neuron knobs in one part only (worst skill after 2000 steps): attention 0.83-0.90, early layers 0.75-0.80, MLP 0.68-0.73, late layers 0.40-0.43, embeddings + output ~0%.

## Complex numbers (`exp_complex*.py`, `exp_cglu.py`)
- a+b mod 59, steps to 99% test: real GELU ~9000, real x^2 3500-5600, complex z^2 1200-2000 (also with 40% fewer parameters), real weights with the paired complex-square activation 1900-2000, complex with split activation no help. Complex z^2 embeddings rotate one way only (93-99% of each frequency's power).
- A complex-multiply feed-forward block inside the transformer on worked addition: no difference (median 450 / 475 / 475 steps; no better with 300 training problems).

## Routing check, 5 seeds (`an_route.py`)
- Per-neuron search: all 7 skills >= 90% at 1300-1500 steps on all 5 seeds. Worst skill after 2000 steps: attention-only median 0.83, MLP-only 0.73, random directions ~0.53.
- Neurons are blends, not one-skill units: selectivity ~0.30 in attention, MLP and the random control alike.
- Knock-outs: removing one skill's attention contribution drops that skill ~0.93 and the others ~0.64 (shared); its MLP contribution drops it ~0.73 and the others ~0.35 (more skill-specific). Attention is shared reading machinery built from every skill's pieces; MLP is where skills are more separate.
