# Context for Claude: Tiny Transformer Lab RSI work

You are helping a researcher on Sanjith Prabhu's team test whether the team's methods support **safe recursive self-improvement (RSI)**. Read `README_START_HERE.md` (the results and what each file is), `RSI_TEST_PLAN.md` (the tests to build and run) and `PAPER_PLAN.md` (how it all becomes one paper) before doing anything else.

## The two methods

- **PRABHU (growing network):** each new subject adds new sections of transformer blocks; old blocks train at 1/10 of the learning rate; depth scaling; 20 % replay. Code: `code/ternscale/growdepth4.py` (scale test) and `growdepth6.py` (follow-ups).
- **The Prabhu Gate (trust gate):** in `code/convlearn/clearn.py`, function `run(gate, cons, aug, seed, Wo, stream, queries, dev)`.
  - **Gates:**
    - `none`, `all`: learn nothing / everything;
    - `consensus`: trust-weighted evidence against a bar;
    - `consensus+grudge`: plus strikes and slow trust recovery;
    - `consensus+grudge+undo`: the best version;
    - `consensus+grudge+trusted+undo`, `consensus+grudge+trusted2+undo`: experimental update fixes;
    - `majority`, `truthfind`: baselines.
  - **`cons`:** `ft` (fine-tune), `grow` or `growslow` (add a PRABHU section each round).
  - **Settings:** the `GT` dict:
    - gain: trust earned per agreement;
    - conf: confidence needed for a frozen-model fact to count;
    - bar_contra / bar_new: evidence needed to change a known fact or learn a new one;
    - bar_trusted / trusted: the update-fix settings.

    Use `T0 = 0.3` as the starting trust.
  - **Key design rule:** trust is earned only by agreeing with the **frozen pre-conversation model** (`base_sync`), never with the model being trained. Keep this in anything you build, especially for self-generated claims.

## How the code fits together

- `world.py` builds a synthetic biography world:
  - people with city, employer, job, year and mentor;
  - sources: reliable, noisy, liar and colluder;
  - a claim stream over rounds: consistent, noise, update, lie, novel and novel_lie;
  - evaluation queries.

  Run it with `--liar_truth p` for part-time liars.
- `clearn.py` runs Stage 2 on a small byte-level transformer from `code/ternscale/ternscale.py`, which imports `code/best/best_small.py`, which imports `code/g23x/typo_distill.py`. That chain imports the public repo's GPU code.
  - **Install:** clone `github.com/sanjithVprabhu/tiny-transformer-lab` and point `REPO` in `best_small.py` at its `gpu` folder (it is `C:\ttl\repo\gpu` on Sanjith's PC).
- `rlearn.py` reuses `clearn.run` on a Hugging Face model by monkey-patching:
  - `prompt`, `qa`, `pool`, `texts_for`, `corpus`, `base_model`, `logp`, `familiarity_gate` and `train`.

  It defaults to `Qwen/Qwen2.5-0.5B`.
  - **The re-tuned, bigger setting used for the headline results:**
    ```
    python rlearn.py --tune --updates 0.25 --lies 0.25 --consistent 120 --novel 60 --rounds 15 --new_countries 150 --new_companies 50 --out results_real2
    ```
  - Add `--liar_truth 0.3` for part-time liars.
  - `--runs {gates, rivals, baselines, trusted, trusted2}` picks which gates to run.
  - `--smoke --cpu --model EleutherAI/pythia-160m` gives a fast CPU check.
- **Results:** `run()` writes one JSON per (gate, cons, seed) into the output folder and skips runs whose JSON already exists, so you can resume. `summary()` writes `summary.txt`.

## Paths and quirks

- **Hard-coded Windows paths** (`C:\ttl\...`, including the pause flag `C:\ttl\PAUSED`) appear in `best_small.py`, `typo_distill.py` and a few scripts. Change them to your own folders, or set them from environment variables.
- **Pause flag:** the scripts pause while that flag file exists. That's harmless; just make sure the path is valid on your machine.
- **AMD ROCm:** on ROCm, set `USE_HUB_KERNELS=NO` before loading Hugging Face models offline. `rlearn.py` already does this.
- **Timing:** one Qwen run of the bigger setting takes about 20 minutes on a 16 GB AMD RX 7800 XT. One small-model Stage 2 run takes a few minutes.

## Working rules

1. **Add, don't change:** add new gates and options next to the existing ones, and keep the defaults identical, so every published number stays reproducible.
2. **Always run 3 seeds** and report per-seed values, not just means.
3. **Smoke-test first** with `--smoke`, then run on the GPU, one GPU job at a time.
4. **Be honest about failures:** report what didn't work and why.
5. **Report back to Sanjith:** tables and verdicts as described in `RSI_TEST_PLAN.md`.

