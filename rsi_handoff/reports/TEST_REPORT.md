# Tiny Transformer Lab: GPU test report

**Machine:** AMD Radeon RX 7800 XT (16 GB, ROCm PyTorch 2.15 on Windows), Ryzen 5 7600X, 31 GB RAM.

**Profile:** "colab", picked automatically for a 16 GB card. That means 3 seeds per arm and the plan's smaller sizes, roughly 100× the CPU lab's models.

**Status (14 Dec):** **the colab suite is complete: 1,618 runs succeeded, 0 left failed.**
- G3 failed twice with GPU faults while other GPU jobs ran at the same time. It succeeded when run alone.
- The PC shut down unexpectedly once (13 Dec, 09:29) while two GPU jobs overlapped. Since then everything runs strictly one GPU job at a time, with a temperature guard.
- Extra experiments the user asked for are listed in **Part 3**. Some are still running and are marked *(running)*.
- The full-profile reruns were **skipped** at the user's choice after the crash.

## The short version

**What held up:**
1. **Skill-aware data mixing (G2):** 35% fewer steps on toy skills.
2. **Compact complex weights (G8/G9/G10):** shift-only complex weights at about 9 bits each match or beat float real models. The best-small recipe makes a model **3× smaller** with a slightly better score.
3. **Sphere token tables:** better text models (G20: 2.08 vs 2.20–2.25 bits per byte; best-small: 1.84 vs 1.90).
4. **Learned per-neuron merging of GPT-2 skills (G3):** worst skill 85% vs 0% for every fixed merge.
5. **Teaching a student with a parent's answers on nonsense input (G22, G23, vocab, GPT-2)** works, with a measurable cost on real models.

**What failed:**
- mixing on real text (G1);
- conjugate spheres;
- the idea that a sphere's best radius scales with size;
- typo fixing (fix-it);
- transfer of abstractions to new tasks;
- attention-only vs MLP-only merging (G3's own criterion).

**What might be new:** a sphere-trained teacher passed its knowledge through 16 answer patterns 68× faster on clock arithmetic. That has **not yet survived its control test (W1, running)**. Everything else lines up with published work; see Part 4.

The verdicts below use each test's own kill criterion from `docs/GPU_TEST_PLAN.md`, checked seed by seed. Numbers come from `results/*/final.json`. They are cross-checked with the repo's `analyze_suite.py`, run through `C:\ttl\tools\run_posix_paths.py`, because the script's path patterns only match `/` paths and would otherwise report "Not run yet" on Windows.

| Test | Question | Verdict | Prediction (GPU_PREDICTIONS.md) |
|---|---|---|---|
| **G2** | Does skill-aware data mixing still save steps at 100× scale? | **HOLDS**: hybrid needs 35% fewer steps, 3/3 seeds, p = 0.042 | 40% chance it holds → it held |
| **G9** | Do 2-bit / shift-only complex weights keep up inside a transformer? | **HOLDS**: every rounded complex arm stays within 1.5× of its float control on most seeds; 2-bit complex beats real ternary on 5 of 6 task-seeds and ties the sixth | 65% chance it holds → it held |
| **G10** | The same on real text | **MIXED**: shift-only complex beats real power-of-two *and* real float on 3/3 seeds (holds); 2-bit complex vs real ternary fails the every-seed test (2/3, effectively level) | 25% chance it holds on every seed → held for shift-only, failed for 2-bit |
| **G1** | Mixing on real text | **FAILS**: no arm beats uniform; plateau and excess end worse on 3/3 seeds; gated ties | 20% chance it holds → it failed, as expected |
| **G8** | Cheap arithmetic weights (small nets) | **HOLDS for shift-only complex** (C-conj-potri within 1.2× of float in every setting); real rounding fails (1.9–4.1× slower with the penalty on) | 65% (with G9) → held |

---

## G2: data mixing on seven skills (`mix_skills.py`)

**Hypothesis (H9).** Choosing which skill to train on next, based on which skills are still unlearned, saves training steps. On CPU: 26% fewer steps, 5/5 seeds.

**Kill criterion.** Hybrid takes at least 15% fewer steps than uniform on most seeds. If it doesn't, the CPU result was a small-model effect.

**Metric.** Steps until all 7 skills reach ≥90% on unseen test items (lower is better). The model is "small" (colab size), batch 128, up to 6,000 steps.

### Clean data

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | vs uniform |
|---|---|---|---|---|---|
| uniform (baseline) | 2,900 | 2,800 | 3,200 | 2,967 | — |
| **hybrid** | **1,700** | **2,200** | **1,900** | **1,933** | **−35% (−41 / −21 / −41), p = 0.042** |
| loss | 2,200 | 2,700 | 3,100 | 2,667 | −10%, p = 0.27 |
| plateau (new arm) | 2,700 | 2,900 | 2,100 | 2,567 | −13%, p = 0.38; only 1 seed improves |
| gated | 2,800 | 2,800 | 3,300 | 2,967 | ±0% |
| hedge (negative control) | 3,900 | 3,900 | 3,000 | 3,600 | +21% slower, as a control should be |

### With an unlearnable "noise" skill mixed in

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | vs uniform |
|---|---|---|---|---|---|
| uniform | 2,600 | 2,600 | 3,000 | 2,733 | — |
| hybrid | 4,300 | 4,000 | 3,800 | 4,033 | **+48% worse**, p = 0.039 |
| gated | 2,100 | 3,500 | 3,400 | 3,000 | +10% worse; 25% better than hybrid |
| plateau | 3,600 | 4,400 | 3,700 | 3,900 | +43% worse |

**Verdict: HOLDS (3/3 seeds).** Hybrid mixing cut steps by a third, more than the CPU's 26%, on a model about 100× larger.

**What it means:**
- **The CPU's main mixing result scales.** On data with clear skills, hybrid mixing is a real training-cost saving.
- **Its known weakness also scales.** Hybrid gets fooled into feeding the unlearnable skill: it was slower than uniform on every noise seed.
- **The gated fix only partly works at this size.** It limits the damage (about 25% better than hybrid) but does not beat plain uniform mixing. The CPU found the same pattern, "fooled by noise unless gated", but here gating alone is not enough.
- **The new plateau-aware arm gives no reliable gain.**
- **Practical read:** use hybrid when data is clean. Detecting junk remains an open problem.

**Against the prediction.** The pre-registered estimate was 40% that hybrid stays ≥15% better. It did, by a wide margin. Per the plan's outcome table, this is the strongest practical result. G1 now decides whether it transfers to real text, where it failed on CPU.

---

## G9: cheap weights inside the transformer (`complex_full.py --wq`)

**Hypothesis.** A complex-valued transformer keeps working when its weights are rounded to very cheap sets:
- **fairy2:** 2-bit, {±1, ±i}, multiplier-free;
- **potri:** powers of two times {±1, ±i}, shift-only.

**Kill criterion.** A rounded complex model reaches 95% within 1.5× of its float control's steps on most seeds, and on plain addition within 1.5× of real-swiglu. The headline comparison is 2-bit complex (fairy2) against real ternary (tern), blocks scope.

**Setup.** Width 256; the models are parameter-matched (complex 3.15M real parameters, real 3.29M). Two tasks: modular addition (cyclic) and plain addition. 3 seeds each.

### Steps to 95% (the criterion's metric)

| Task | Arm | Seed 0 | Seed 1 | Seed 2 | Worst ratio vs control | Pass? |
|---|---|---|---|---|---|---|
| modadd | complex float (control) | 500 | 750 | 500 | — | |
| modadd | complex fairy2 (2-bit, blocks) | 500 | 500 | 500 | 1.0× | ✅ |
| modadd | complex potri (blocks) | 500 | 500 | 500 | 1.0× | ✅ |
| modadd | complex potri (all weights) | 500 | 750 | 500 | 1.0× | ✅ |
| plain | complex float (control) | 500 | 500 | 750 | — | |
| plain | complex fairy2 (2-bit, blocks) | 500 | 750 | 500 | 1.5× (seed 1, at the limit) | ✅ |
| plain | complex potri (blocks) | 1,000 | 750 | 500 | 2.0× on seed 0 only | ✅ on most seeds |
| plain | complex potri (all weights) | 500 | 1,000 | 500 | 2.0× on seed 1 only | ✅ on most seeds |
| plain | real-swiglu float (reference) | 500 | 500 | 500 | — | |

### Steps to 99%: 2-bit complex vs real ternary, the headline comparison

| Task | Seed | Complex fairy2 (2-bit) | Real ternary | Winner |
|---|---|---|---|---|
| modadd | 0 | 1,000 | 1,500 | complex |
| modadd | 1 | 1,000 | 2,750 | complex |
| modadd | 2 | 750 | 1,250 | complex |
| plain | 0 | 1,500 | 3,000 | complex |
| plain | 1 | 1,250 | 1,250 | tie |
| plain | 2 | 1,000 | 1,250 | complex |

Mean steps to 99% across both tasks:

| Arm | Mean |
|---|---|
| Complex float | 1,125 |
| Complex 2-bit | 1,083 |
| Complex shift-only (blocks) | 1,042 |
| Real float | 1,333 |
| Real ternary | 1,833 |
| Real power-of-two | 1,417 |
| Real power-of-two (blocks) | 1,750 |

**Verdict: HOLDS.**
- **Rounding costs complex weights almost nothing.** On modular addition the 2-bit complex model was faster than its own float version.
- **2-bit complex beat real ternary on 5 of 6 task-seeds and tied the sixth.** It used about 40% fewer steps to 99% and was much more consistent: real ternary swung from 1,250 to 3,000 steps.

**Caveats:**
- **The advantage is per step, not per second.** One complex step costs about 2× wall-clock on this GPU (about 29 vs 54 steps/s), so in seconds the two are roughly even (complex 2-bit median 31–41 s, real ternary 22–25 s). A multiplier-free chip is the setting where that could change; this GPU still does full multiplies.
- **These are easy synthetic tasks.** Every arm reaches 99% eventually. G10 (real text) is the meaningful test.

**Against the prediction.** The estimate was 65% that shift-only complex stays within 1.5× of float on cyclic tasks. It did: 1.0× on every modadd seed.

---

## G10: cheap weights on real text (`text_cheap.py`)

**Question.** Do the rounded complex weights from G9 hold up on real text, the setting that matters?

**Setup:**
- Byte-level models trained on prose, code and maths: width 256, 4 layers, context 128, 5,000 steps, 3 seeds.
- Rounding is applied inside the blocks only (`wq_scope=blocks`).
- Metric: validation bits per byte. Lower is better.

**Kill criterion (`analyze_suite.py`):** a complex cheap arm is worth pursuing only if its mean bits per byte is below its real rival's on every seed. The pairs are:
- 2-bit complex (fairy2) vs real ternary (1.58 bits), the iFairy comparison.
- Complex shift-only (potri) vs real power-of-two, and vs plain real float.

### Mean bits per byte, paired by seed

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| Real float | 1.917 | 1.882 | 1.905 | 1.901 |
| Real ternary | 2.013 | 2.032 | 2.035 | 2.027 |
| Real power-of-two | 1.921 | 1.917 | 1.954 | 1.930 |
| Complex float | 1.834 | 1.832 | 1.845 | **1.837** |
| Complex 2-bit (fairy2) | 2.006 | 2.028 | 2.069 | 2.034 |
| Complex shift-only (potri) | 1.892 | 1.876 | 1.896 | **1.888** |

### Head-to-head on every seed

| Comparison | Seed 0 | Seed 1 | Seed 2 | Verdict |
|---|---|---|---|---|
| Shift-only complex vs real power-of-two | wins (−0.029) | wins (−0.041) | wins (−0.058) | **HOLDS, 3/3** |
| Shift-only complex vs real **float** | wins (−0.025) | wins (−0.006) | wins (−0.009) | **beats it on 3/3** |
| 2-bit complex vs real ternary | wins (−0.007) | wins (−0.004) | **loses (+0.034)** | **FAILS, 2/3** |
| Complex float vs real float | wins (−0.083) | wins (−0.050) | wins (−0.060) | complex better on 3/3 |

**Verdict: MIXED. It depends on which cheap weight set you pick.**
- **Shift-only complex (potri) holds clearly.** Its weights need no multiplier, only shifts and swaps. It beat its real rival (power-of-two) on every seed, by about 2.6% on average. It also beat the **full-precision real model** on every seed (1.888 vs 1.901 mean). On this test, a model with multiplier-free weights matched or beat an ordinary float transformer of the same size.
- **2-bit complex (fairy2) fails the strict test.** It edged out real ternary on seeds 0 and 1 by tiny margins (0.004–0.007 bits per byte), then lost seed 2 by 0.034. The two are effectively level (means 2.034 vs 2.027), and fairy2 uses 2 bits per weight against ternary's 1.58. So the iFairy-style claim that 2-bit complex beats ternary does not hold on text at this scale.
- **Complex itself helps on text.** Complex float beat real float by about 3.4% on every seed. The biggest gap is on maths (1.866 vs 2.065), which fits the cyclic-structure story from G4/G9.

**Why the two cheap sets differ:**
- Shift-only rounding cost the complex model about 2.8% (1.837 → 1.888).
- 2-bit rounding cost it about 10.7% (1.837 → 2.034).
- On real text the coarser 4-value set {±1, ±i} throws away too much. On G9's toy tasks it lost almost nothing.

**Caveats:**
- **Per step, not per second.** A complex step is about 7–10% slower here (11.8–12.1 vs 13.0–13.2 steps/s at this width), much less than the 2× seen in G9.
- **Short runs.** 5,000 steps is early in training; the gaps may grow or shrink. The full-profile rerun (phase 2) will check this.
- **Small margins.** The shift-only vs real-float margin is small on seeds 1 and 2 (0.006–0.009 bits per byte). Three seeds support "at least as good as float", not "better than float".

**Against the prediction.** The estimate was 25% that the complex cheap arm beats its real rival on text on every seed.
- For shift-only complex vs power-of-two, it did, so that part beat the odds.
- For 2-bit complex vs ternary, it did not.
- The plan's "if it holds" consequence ("the hardware angle (multiplier-free chips) becomes real") applies to the shift-only set.

---

**Bits per weight (added after G8).** Shift-only complex (potri) is **not** a 2-bit format. The repo stores each complex potri weight in about 9 bits (`cheap_math.py` BITS, `text_cheap.py` docstring): about 4.5 bits per real number. Real power-of-two uses 4 bits per weight. The potri-vs-power-of-two comparison is therefore roughly fair on bits per real number. The models are parameter-matched (G9: 3.15M vs 3.29M real parameters). The only true 2-bit complex arm is fairy2, and on text it did not win.

---

## G1: mixing on real text (`mix_text.py`, analysed with `analyze.py --size small`)

**Hypothesis (H9 on real text).** Steering the mix of text domains (prose, code, maths, plus unlearnable noise and trivially repetitive text) toward what is still learnable reaches uniform mixing's quality sooner. On CPU the mixing gain disappeared on real text.

**Kill criterion.** Plateau or excess reaches uniform's final target loss at least 15% sooner on most seeds without ending worse.

**Metric.** Mean validation loss on the three target domains (prose, code, maths); lower is better. Small model, 5,000 steps, 3 seeds. small_ref (reference model) ends at 1.569.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | Paired vs uniform |
|---|---|---|---|---|---|
| uniform | 1.175 | 1.184 | 1.164 | 1.174 | — |
| gated | 1.178 | 1.162 | 1.176 | 1.172 | −0.002 (+0.003 / −0.022 / +0.012): level |
| loss | 1.211 | 1.196 | 1.201 | 1.203 | +0.028, worse on 3/3 |
| hybrid | 1.202 | 1.212 | 1.221 | 1.211 | +0.037, worse on 3/3 |
| excess | 1.218 | 1.224 | 1.247 | 1.230 | +0.055, worse on 3/3 |
| plateau | 1.225 | 1.248 | 1.258 | 1.244 | +0.069, worse on 3/3 |

Steps to reach uniform's final loss (1.174): uniform 4,600 on one seed only; gated 4,400 and 4,600 on two seeds; **plateau and excess never reach it.**

**Verdict: FAILS.** Neither plateau nor excess gets there sooner; both end worse on every seed.

**Why:**
- **Loss and hybrid are fooled by the noise domain.** They put about 54% of batches on noise, which can never be learned. That reproduces the G2 noise weakness on real text.
- **Excess and plateau over-feed the repeat domain** (30–45%). They end worst of all.
- **Gated mixing avoids the trap** (noise and repeat held at 3%) and ties uniform. It does not beat uniform.

**Against CPU and the prediction.** The CPU lab saw the mixing gain vanish on real text; the GPU agrees at 100× scale. The prediction gave 20% that G1 holds, so this is the expected outcome. Per the plan's outcome table ("G2 holds, G1 fails"), mixing helps when data has clear skills, not on smooth text domains. The suggested next step is skill-labelled real data.

---

## G8: cheap-arithmetic weights in small nets (`cheap_math.py`)

**Hypothesis (H19).** Weights a chip can apply without a multiplier (shifts, sign swaps, swapping real and imaginary parts) train about as fast as float weights.

**Kill criterion.** A rounded arm is worth keeping if it reaches 99% within 1.5× its float control's steps on most seeds. Controls: R-pot and R-tern vs R; C-* vs C; C-conj-* vs C-conj.

**Setup.** a + b mod p with p = 59 and 97, output penalty 0 or 0.1, 5 seeds each: 220 runs, 0 failed.

Bits per stored weight: real ternary 1.58, real power-of-two 4, complex fairy 2, complex pot4 5, complex potri 9 (per complex number).

### Median steps to 99% (5 seeds)

| Arm | Bits | p59 pen0 | p97 pen0 | p59 pen0.1 | p97 pen0.1 |
|---|---|---|---|---|---|
| R (float) | fp32 | 3,500 | 2,000 | 800 | 700 |
| R-pot | 4 | 3,300 | 2,000 | 2,400 (3.0×) | 1,300 (1.9×) |
| R-tern | 1.58 | 6,200 (1.8×) | 2,500 | 3,300 (4.1×) | 2,300 (3.3×) |
| C (float) | fp32 | 1,700 | 1,300 | 700 | 500 |
| C-fairy | 2 | 1,900 | 1,000 | 1,200 (1.7×) | 1,000 (2.0×) |
| C-pot4 | 5 | 2,200 | 1,000 | 1,100 (1.6×) | 900 (1.8×) |
| C-potri | 9 | 1,800 | 1,200 | 900 | 700 |
| C-conj (float) | fp32 | 800 | 600 | 500 | 400 |
| C-conj-fairy | 2 | 900 | 500 | 800 (1.6×) | 600 (1.5×) |
| C-conj-pot4 | 5 | 800 | 600 | 700 | 500 |
| **C-conj-potri** | 9 | **700** | **500** | **600** | **400** |

(Ratios shown only where they exceed about 1.5× the arm's own control.)

**Verdict: HOLDS for shift-only complex; FAILS for real rounding.**
- **C-potri and C-conj-potri pass in all four settings.** C-conj-potri is never more than 1.2× its float control and is the fastest arm overall (400–700 steps). C-conj-pot4 also passes everywhere.
- **2-bit complex (fairy) passes without the output penalty and fails with it** (1.5–2.0×). It counts as mixed.
- **Real rounding fails once the penalty is on:** power-of-two is 1.9–3.0× slower than float, and ternary 3.3–4.1×.
- **Complex vs real outright:** every complex cheap arm beats every real cheap arm in every setting. With no penalty, 2-bit complex (fairy, 1,000–1,900 steps) is faster than real float (2,000–3,500).

**Against CPU and the prediction.** The CPU result ("complex yes, real power-of-two about 3× slower") reproduces almost exactly: real power-of-two is 3.0× slower at p59 with the penalty on. The prediction gave 65% for "shift-only complex within 1.5×", and it held. The plan's outcome row "G8 holds for C-conj-potri" applies. The next step is to measure real speed with a shift/add kernel; the repo has none, so G18 will not show a speed-up.

**Caveat, wall-clock.** A complex step costs about 2.5–3× a real step here (about 140 vs 360–470 steps/s). C-conj-potri is still about 1.3× faster than R-pot in seconds (about 2.8 s vs 3.6–3.8 s per run). The win in steps is much larger than the win in seconds on a GPU that multiplies anyway.

---

## G17: number tokens initialised as waves (helix) vs pre-trained GPT-2 embeddings vs from scratch (24/24 runs, d=256, 3 seeds)

| Arm | Steps to 95% per seed | Final accuracy per seed |
|---|---|---|
| **helix-init** (start number embeddings on a helix, then let them learn) | **500 / 500 / 500** | **0.993 / 0.997 / 0.995** |
| pretrained (GPT-2 embeddings) | 11,000 / 7,250 / 6,500 | 0.989 / 0.967 / 0.982 |
| collapse500 | never | 0.82 / 0.85 / 0.81 |
| sphere | never | 0.76 / 0.87 / 0.78 |
| free (from scratch) | never | 0.73 / 0.77 / 0.77 |
| adaptive c0.9 p3 | never | 0.41 / 0.35 / 0.39 |
| helix-lock (helix frozen) | never | 0.15 / 0.15 / 0.15 |
| adaptive c0.7 p2 | never | 0.15 / 0.02 / 0.01 |

**Kill criterion:** helix is worth pursuing if it reaches 95% sooner than free on every seed. The strong result is matching pretrained.

**Verdict: HOLDS, strongly.** On every seed, helix-init hits 95% in 500 steps. Free never gets there in the budget, and pretrained GPT-2 needs 13–22× more steps. That beats the "strong result" bar. The helix has to be a starting point, though: frozen (helix-lock) the model fails completely, at 15%. The two adaptive variants also failed.

---

## G23: learning from nonsense, on English text (39/39 runs)

**Setup.** The parent is a byte GPT trained on English (1.94–1.96 bits per byte, lower is better). Each student copies only the parent's answers on a given input. Results are held-out English bits per byte, seeds 0 / 1 / 2:

| Student input | Bits per byte |
|---|---|
| real text, distilled (reference) | 2.053 / 2.044 / 2.044 |
| real text, hard labels (normal training) | 2.073 / 2.065 / 2.085 |
| junk half + labels half | 2.104 / 2.087 / 2.091 |
| **junk (bytes / letters / salad / shuffle mix)** | **2.200 / 2.194 / 2.185** |
| junk, different init | 2.205 / 2.207 / 2.181 |
| word salad | 2.276 / 2.237 / 2.264 |
| letters scrambled inside words | 2.398 / 2.370 / 2.401 |
| random letters | 3.314 / 3.264 / 3.328 |
| random bytes | 3.612 / 3.584 / 3.605 |

**Verdict: FAILS the kill criterion on text** (junk must beat labels; it loses on every seed, by about 0.12 bits per byte).
- Junk still teaches a lot: 2.19 is far better than an untrained model, and nearly as good as normal training.
- How much it teaches follows how close the input is to real language: salad > shuffle > letters > bytes.
- A different init gives the same result, so a shared start is not the explanation.
- This contrasts with numbers (G22), where nonsense beat labels about 3×.

**Add-on G23x (the user's idea; in progress, seed 0 so far).** Text that is wrong in specific ways (typos, misspellings, bad grammar, dropped/doubled/swapped letters, caps) transfers almost fully: 2.05–2.10, matching normal training. The bad-grammar student scores 84.5% on grammar minimal pairs, against 80% for normal training. A section with the full table follows when all seeds are done.

**G24 early (seed 0): how many of the parent's "modes" carry the knowledge.** The student copies only the parent's top-K answer directions:

| Modes kept | Numbers (G22 task, accuracy) | Text (bits per byte) |
|---|---|---|
| 4 | 0.03 | 3.92 |
| 16 | 0.80 | 2.80 |
| 64 | 0.907 | 2.198 |
| all | 0.911 | 2.200 |

The pattern is the same in both domains: the top 64 modes carry everything, 16 carry part, and 4 carry almost nothing.

---

## G22: absurdity anomaly — learning from a parent's answers on nonsense (48/48 runs)

**Hypothesis.** A student that sees only the parent's soft answers on nonsense inputs learns the real task (a + b mod p). Kill criterion: junk-trained students must beat label-trained students at equal steps on every seed.

The parent reaches 0.997 test accuracy. Every student gets 2,000 examples. The table gives student test accuracy per seed (0 / 1 / 2):

| Student trained on | Final accuracy | Reached 90%? |
|---|---|---|
| **junk inputs, parent soft answers (same init)** | **0.911 / 0.920 / 0.943** | 3 of 3 |
| junk, temperature 4 | **0.967 / 0.984 / 0.977** | 3 of 3 |
| **junk, different init from parent** | **0.941 / 0.923 / 0.937** | 3 of 3 |
| real inputs, hard labels | 0.322 / 0.259 / 0.291 | 0 of 3 |
| real inputs, parent soft answers | 0.307 / 0.224 / 0.247 | 0 of 3 |
| junk + labels mixed | 0.571 / 0.270 / 0.326 | 0 of 3 |
| random noise inputs | 0.205 / 0.137 / 0.673 | 0 of 3 |
| out-of-range inputs | 0.02–0.05 | 0 of 3 |
| junk, top 64 modes kept | 0.907 / 0.909 / 0.945 | 3 of 3 |
| junk, drop 4 random modes | 0.911 / 0.908 / 0.938 | 3 of 3 |
| junk, drop 4 periodic modes | 0.850 / 0.816 / 0.850 | 0 of 3 |
| junk, drop 8 periodic modes | 0.690 / 0.729 / 0.743 | 0 of 3 |
| weak parent (0.31), any variant | 0.19–0.30 | 0 of 3 |

**Verdict: HOLDS, strongly, on every seed.**
- With the same 2,000 examples, students trained on the parent's answers to nonsense reach 91–98%. Students trained on real labels reach only 22–32%.
- A student started from a different init still reaches 92–94%, so the effect is not just a shared starting point.
- The knowledge sits in the parent's few periodic (wave) output modes. Removing 4–8 of them costs 10–25 points, while removing random modes costs nothing. This is the same wave structure seen in G17 and G21.
- A weak parent passes nothing on.
- **Caveat:** this is one small arithmetic task, and the text version (G23) is still running.

---

## G21: combining the tricks (297/297 runs)

**Small number net (a + b mod p, real-number model, median steps to 99% over 5 seeds, no penalty):**

| Arm | p = 59 | p = 97 |
|---|---|---|
| R (plain real baseline) | 3,500 | 2,100 |
| R + power-of-two weights | 3,800 | 2,100 |
| **collapse100 + sphere** | **400** | **400** |
| **collapse100 + sphere + power-of-two weights** | **500** | **400** |
| collapse50 grad | 500 | 300 |
| collapse100 grad | 700 | 400 |
| adaptive c0.7 p2 + sphere | 600 | 500 |
| tunerJ8 + sphere | 1,100 | 400 |
| collapse100 + sphere + ternary weights | 3,000 (2 of 5 seeds never got there) | unstable |
| tunerJ4 (narrow d = 4–8) | mostly never | — |

**Language-model setup (G17's model, d = 256, steps to 95% per seed):** tunerJ16 took 1,000 / 500 / 250 steps. **tunerJ16-frozen took 250 / 250 / 250**, with final accuracy 0.998–1.000. That is faster than helix-init (500 / 500 / 500) and 26–44× faster than pre-trained GPT-2 embeddings. The adaptive-fourier, -grad and -eigen variants were slow (9,500–18,000 steps) or never reached 95%.

**Reading.**
- The tricks stack. Collapsing onto a few waves plus a sphere constraint reaches 99% about **5–9× faster than the plain real model** on every seed.
- Power-of-two (shift-only) weights can be added at almost no cost: 400–500 steps, against 3,800 for real + power-of-two alone.
- Ternary weights break the combination.
- On the language-model number task, a fixed wave "tuner" start (J16, frozen) beats even the helix.

**Caveat:** this is still arithmetic only, and the plain G12/G15 baselines for these arms run later in the suite.

---

## G25: what a parent's "junk" encodes (anti-training mechanism, `results/G25_MODE_INTERP.md` + G22/G23 quick runs)

**Question.** A student copies a parent's answer distribution on nonsense prompts only (H21, "absurdity anomaly"). Which parts of that junk carry the skill?

**Number model (parent: helix-init, 99.7% accurate; student never sees a right answer; 2,000 steps, 3 seeds):**

| Junk given to the student | Final accuracy per seed |
|---|---|
| full junk | 0.911 / 0.920 / 0.943 |
| top 64 noise modes only | 0.907 / 0.909 / 0.945 |
| top 64, minus 4 random modes | 0.911 / 0.908 / 0.938 |
| top 64, minus 8 random modes | 0.890 / 0.890 / 0.945 |
| **top 64, minus 4 periodic modes** | **0.850 / 0.816 / 0.850** |
| **top 64, minus 8 periodic modes** | **0.690 / 0.729 / 0.743** |

**Reading.**
- Removing random modes costs almost nothing. Removing the same number of periodic modes (period 2/5/10) costs 6 to 22 points, on every seed. The transferable skill lives in the periodic, frequency-like structure of the parent's wrongness.
- The mode analysis agrees. In all 3 number parents, 5 of the top 16 modes are cleanly readable as mod 5, mod 10 or parity patterns (R² 0.6–0.93). The top 3 modes carry about 45% of the variance.
- **Text model: no such structure.** 0 of 16 modes are readable as a byte class. They mostly echo the current input byte (input R² 0.3–0.7). The quick G23 student (seed 0) reached 2.20 bits per byte against the parent's 1.96.

**Verdict (preliminary, quick-run batch).** It holds on numbers: junk transfer works, and the mechanism is the periodic modes. It is weak on text. The full G22–G24 tests (with label baselines and different-start students) come later in the suite and decide the kill criteria.

---

*The remaining G-tests and a final summary will be added as they finish. The deferred "are cheap complex models really lighter?" check (parameter counts, bits per weight, G18's packed size) waits on G18.*


---

# Part 2: the rest of the suite

The numbers come from `analyze_suite.py` (full output: `C:\ttl\reports\analyze_suite_final.txt`). Steps are "steps to reach the target", so lower is better. Medians are over 3–5 seeds.

## G3: merging single-skill fine-tunes of GPT-2 (`merge_lm.py`)

**Question.** Can 7 separately fine-tuned GPT-2 copies be merged into one model that does all 7 skills, and does attention or the MLP carry the skills?

**Setup.** Each copy learns one skill, reaching 90–100% on it. The skills are add, add3, reverse, sort, digitsum, affine and swap. A model trained on all 7 at once reaches 87–100%.

| Merge | Worst skill | Mean skill |
|---|---|---|
| Sum of the 7 changes | 0.00 | 0.00 |
| Average | 0.00 | 0.01 |
| TIES (published method) | 0.00 | 0.04 |
| Sum × 0.3 / 0.5 / 0.7 | 0.00 | 0.05 / 0.01 / 0.00 |
| **Learned mix per neuron** (1.16 M coefficients) | **0.85** | ~0.97 |
| Learned per attention block / MLP / early layers / late layers | 0.82 / 0.82 / 0.80 / 0.81 | |
| Learned per tensor (1,036 coefficients) | 0.13 | |
| Random mix (control) | 0.19 | |

- The skill changes are nearly independent: cosine similarity between them is 0.01–0.25.
- **Knock-out test.** Removing a skill's MLP change costs that skill 0.75; removing its attention change costs 0.40. Other skills lose about 0.12 either way.

**Verdict:**
- **Fixed merges fail completely.** Learned fine-grained merging works, with the worst skill at 0.85.
- The kill criterion ("attention-only clearly better than MLP-only") **FAILS**: both score 0.82. The knock-out test suggests the **MLP carries more of each skill**.
- **Literature:** task arithmetic (Ilharco 2023) reported the same near-orthogonality. AdaMerging (2024) learns per-layer coefficients; per-neuron is a finer version of it.

## G4 / G5: complex multiplication and fully complex transformers on cyclic tasks

| Task | Real (gelu / real-swiglu) | Best complex | Ratio |
|---|---|---|---|
| G4 clock | 1,750 | cglu 1,250 | 0.71× |
| G4 modadd | 1,500 | bilinear 1,500 | 1.0× |
| G4 plain addition (control) | 1,500 | cglu 1,000 | 0.67× |
| G5 modadd | 1,500 | cplx-rope-cmul-impen 750 | 0.50× |
| G5 weekday | 19,000 (1 seed never got there) | cplx-rope-cmul 10,750 | 0.57× |
| G5 plain addition | 750 | cplx-phase-cmul 500 | 0.67× |

**Verdict: MIXED.**
- Complex models are faster and more reliable on the hardest cyclic task (weekday: 0.57×, every seed finished).
- But they are also faster on plain addition, the control. So the gain isn't specific to cyclic structure, as the hypothesis needed.
- Splitting complex numbers into separate real and imaginary parts (cplx-rope-split) was the worst arm on weekday.

## G6 / G7: how to build the complex embedding, and complex-number conditions

- **G6.** Cartesian complex embeddings learn mod-p addition in 1,700 steps, real ones in 3,500, and phase-only in 3,400.
  - A small penalty on the real part's magnitude helps a lot: **400–600 steps**. It helps real embeddings too (600–800).
- **G7.** **Conjugate tying (C-conj) halves the steps**: 800 vs 1,900 for the same model without the conjugate tie, at p = 59; 600 vs 900 at p = 97.
  - Phase-only weights are slow (5,000).
  - A Fourier reparametrisation of real weights is slow (13,200) unless it gets L1 sparsity (1,100).
- **Verdict:** HOLDS for conjugate tying and for sparse Fourier weights.

## G11: loss-surface shape

- Rounded complex models have flatter valleys: the peak steepest curvature on modadd is 328 for complex-potri vs 1,682 for real-pot.
- All models reach 99–100%.
- **Verdict:** HOLDS (descriptive). Shift-only complex weights train on a smoother surface.

## G12 / G15 / G21: "physics" constraints and combinations (small mod-p nets)

**Baseline:** a plain real net, R, takes 3,500 steps (p = 59) and 2,100 steps (p = 97).

| Arm | Steps to 99%, p59 / p97 |
|---|---|
| Sphere | 600 / 600 |
| Collapse onto 100 waves (collapse100) | 600 / — |
| Collapse onto 100 waves + sphere | **400 / 400** |
| Collapse onto 50 waves, gradient-chosen | 500 / 300 |
| Learnable frequency dials (tunerJ8, lr 0.003) | 700 / **200**, but unstable: 1 of 5 seeds never finished |
| Ring-L1 | 900 / 800 |
| Box-L1 | 1,700 / 1,300 |

- The ring beats the box, so the boundary condition should match the task.
- **Width:** below d = 8 nothing learns reliably. Wave-structured arms help a little at d = 6–8.
- **Verdict:** HOLDS. Keeping only a few waves plus a sphere is the fastest combination, 5–9× fewer steps than R.

## G13: wave priors on a transformer's digit embeddings

- All priors reach 95% at about the same time as free embeddings (500–750 steps).
- The box prior is steadier to 99%: 2,000–3,000 steps vs 1,000–10,250 for free.
- **Verdict:** FAILS the kill criterion (95% sooner on most seeds).

## G14 / G16 / G19: geometry of embeddings

- These are descriptive analyses: `results/GEOMETRY.md`, `results/G16_LLM_GEOMETRY.md`, `results/G19_MULTIMODAL_GEOMETRY.md`.
- Pretrained LLM number tokens sit on a low-dimensional helix-like curve, as published work reports.

## G17: number tokens initialised as waves

| Arm | To 99% per seed | Final accuracy |
|---|---|---|
| Helix init | 500 / 500 / 750 | 0.99–1.00 |
| Frequency dials (tunerJ16) | 250–1,250 | ≈1.00 |
| Pretrained GPT-2 embeddings | 11,000–14,750 | 0.97–0.99 |
| Free (from scratch) | never | 0.73–0.77 |

**Verdict: HOLDS strongly.** A hand-made wave start beats GPT-2's own learned embeddings by about 20×.

## G18: inference speed

- See `results/INFERENCE.md`.
- Complex models run at about 90% of real-model throughput in PyTorch: about 214k vs 236k tokens/s in the best-small runs.
- No custom kernels were used, so the storage savings don't yet turn into speed.

## G20: across modalities

| Modality | Base | Sphere |
|---|---|---|
| Text (bits per byte) | 2.20–2.25 | **2.08** on every seed, reaching base's final quality in 3,000–3,750 steps |
| Image (CIFAR-10) | ~0.59 | ~0.60 |
| Omni | 0.86 | 0.86 |
| Video, audio | 100% | 100% |

**Verdict:** the sphere clearly helps text; on other modalities there's no real difference.

## G24: the shape of wrongness vs transfer

- See `results/G24_ANTI_PROBE.md`.
- A student copying only a parent's top-K answer directions learns as well as one copying everything once K = 64, for numbers and bytes.
- This motivated the vocabulary and GPT-2 add-ons. For language, the needed K is bounded by the model's hidden size (Part 3).

---

# Part 3: add-on experiments (asked for during the run)

## Vocabulary test: does the compact core hold for word-level vocabularies?

- **Setup:** token GPT, d = 256, 4 layers, 2 seeds. Scores are bits per byte on held-out English; lower is better.

| Vocab | Parent | Labels | Real-text teaching | Nonsense, all | Nonsense, 16 | Nonsense, 64 | Nonsense, 256 |
|---|---|---|---|---|---|---|---|
| 1,024 | 1.68 | 1.80 | 1.75 | 1.99 | 2.74 | 2.29 | 1.99 |
| 4,096 | 1.61 | 1.71 | 1.66 | 1.78 | 2.39 | 2.07 | 1.78 |
| 16,384 | 1.58 | 1.64 | 1.61 | **1.64 (= labels)** | 2.14 | 1.88 | 1.64 |

**Findings:**
- **Nonsense teaching improves as the vocabulary grows.** At 16,384 tokens it ties ordinary training.
- 256 patterns are exactly as good as all answers: the parent's hidden size is 256, and a model's answers can't vary in more directions than that.
- 16 or 64 patterns lose a lot.

## GPT-2 test: the same on a real pretrained model

**Part A: how many patterns rebuild GPT-2's answers?** Fitted on nonsense, judged on real text.

| Model (hidden size) | 16 patterns: KL, bits/byte | 256 patterns | 1,024 patterns |
|---|---|---|---|
| GPT-2 (768) | 3.95 bits, 2.18 | 0.93, 1.54 | **0.0003, 1.316 (= GPT-2's 1.316)** |
| GPT-2 medium (1,024) | 4.51, 2.14 | 1.37, 1.50 | 0.0004, 1.19 (exact) |
| Pythia-160m (768) | 3.52, 2.15 | 0.82, 1.54 | 0.019, 1.33 |
| Qwen2.5-0.5B (896) | 5.15, 2.27 | 1.75, 1.49 | 0.0, 1.11 (exact) |

- **The rebuild becomes exact once the pattern count reaches the hidden size**: the softmax bottleneck.
- At small counts, simply keeping the top-K most likely tokens is better than K patterns: GPT-2 top-16 tokens give KL 1.96, against 3.95 for 16 patterns.

**Part B: a small student taught by GPT-2.** 3,000 steps, 2 seeds; bits per byte.

| Student taught by | Seed 0 | Seed 1 |
|---|---|---|
| GPT-2's answers on real text | 1.761 | 1.755 |
| Labels only | 1.790 | 1.784 |
| GPT-2's answers on nonsense | 2.052 | 2.063 |
| Nonsense, 1,024 patterns | 2.051 | *(running)* |
| Nonsense, 256 patterns | 2.140 | 2.135 |
| Nonsense, 64 patterns | 2.251 | 2.252 |
| Nonsense, 16 patterns | 2.367 | 2.369 |

**Verdict:**
- Teaching on nonsense works on GPT-2 but costs about 0.3 bits per byte against real-text teaching. It doesn't tie, unlike the small 16k-vocabulary models.
- The "compact core" is real but is the known softmax bottleneck (rank ≤ hidden size).

## Best small model: combining what worked

- **Setup:** byte LM on prose, code and maths; d = 256, 4 layers, 5,000 steps, 3 seeds.

| Arm | Seeds | Mean bits/byte | Storage | Tokens/s |
|---|---|---|---|---|
| real | 1.917 / 1.882 / 1.905 | 1.901 | 6.6 MB | 236k |
| real-sphere | 1.832 / 1.826 / 1.851 | 1.837 | 6.6 MB | 234k |
| real-kd | 1.808 / 1.793 / 1.819 | **1.807** | 6.6 MB | 234k |
| cplx-potri | 1.892 / 1.876 / 1.896 | 1.888 | **2.2 MB** | 214k |
| cplx-potri-sphere | 1.881 / 1.882 / 1.910 | 1.891 | 2.2 MB | 216k |
| **cplx-potri-sphere-kd (the recipe)** | 1.844 / 1.849 / 1.863 | **1.852** | **2.2 MB** | 211k |

The teacher is d = 384, 6 layers, 1.697 bits per byte, 21.7 MB.

**Verdict:**
- The recipe is **3× smaller than the plain model and better on every seed**: 1.852 vs 1.901.
- The best quality comes from teaching alone (real-kd, 1.807).
- The sphere helps the real model (−0.064) but not the compressed complex one.

## Sphere geometry tests

- **Part 1: conjugate spheres on a byte LM, 3 seeds.**

  | Model | Bits/byte |
  |---|---|
  | real | 1.901 |
  | real-sphere | 1.846 |
  | complex | 1.837 |
  | complex + sphere | 1.841 |
  | complex + conjugate spheres | 1.840 / 1.849 |

  - Conjugate spheres don't help, and they spread the answers over more patterns: effective rank 17 vs 11.5. **FAILS.**
- **Part 2: radius vs size.** The best fixed radius is about 1 at every width (64–256) and context length (32–512), and a learned radius lands there too. Large radii hurt: 2.58 vs 2.21 at d128.
  - On clock arithmetic, a large radius with many numbers in a narrow model fails outright (p = 197, d = 128, r = 32: 47%).
  - "The radius scales with size" **FAILS**; "keep it small" holds.
- **Cleanliness.** Spheres make the number-token waves cleaner: about 70–80% of power in 5 frequencies vs about 40%. But learning is about 2× slower than with no sphere. **MIXED.**
- **Part 4: teaching through few patterns.** Clock arithmetic p = 97, 3 seeds.

  | Patterns passed on | Student of a sphere teacher | Student of a plain teacher |
  |---|---|---|
  | 8 | 0.65 | 0.51 |
  | 16 | **0.988, 95% reached at 500 steps** | 0.931, 95% reached at ~34,000 |
  | All | 1.00 | 1.00 |

  - **Promising, but it needs the softness control (W1).**

## Abstraction ("cats have 4 legs": shared traits, groups)

**Setup:** real-swiglu d128, 3 seeds.

| Experiment | Verdict | Detail |
|---|---|---|
| **E3: taxonomy** | **HOLDS** | Held-out shared traits are inferred at 1.0 while member-specific ones stay at chance. Editing one trait direction switches the trait 100% of the time and keeps the rest 93%. A random direction does nothing. |
| **E6: nonsense teaching** | **HOLDS** | Student 0.99–1.00 with full answers; 0.79–0.98 with 16 patterns. |
| **E4: groups of order 24** | **MOSTLY HOLDS** | Abelian groups learned on every seed; D12 and S4 on 2 of 3; A4×Z2 failed. Geometry score 0.45–0.90 vs 0.01–0.05 for random. |
| **E1, E2, E5: one problem in 3 disguises, transfer to a new disguise, prior groups** | **FAIL** | No shared structure is reused; no transfer. |

**Literature:** Chughtai et al. 2023 found group representations, and later papers dispute how universal they are.

## Typo (G23x) and fix-it

- Students learn from a parent's answers on typo-corrupted text.
- **Fix-it** (repairing the typos) did worse than just copying the input. **FAILS.**

## GPT-2 with a sphere *(running)*

- **Teachers:** GPT-2 as downloaded; GPT-2 fine-tuned normally; GPT-2 fine-tuned with its token table moved gradually onto a sphere. Moving it all at once wrecks GPT-2.
- **Measured:** compactness at K patterns, and students taught by each teacher on nonsense through 16 and 64 patterns, and full answers.

## Next wave *(queued)*

| Run | Question |
|---|---|
| **W1** | Does the sphere's teaching advantage survive a temperature-matched plain teacher? This decides whether the sphere result is new. |
| **W2** | The same on a 4,096-word language model. |
| **W3** | Does 12,000-step nonsense teaching from GPT-2 catch up with real-text teaching? |
| **W4** | The best-small recipe at 2.3× the size. |

## Canyon: train on pieces separately, then join them (the user's idea)

The hypothesis: models trained independently on separate pieces of the data can be joined mathematically into one model about as good as training on everything (Theorem 0: the union's solutions are the intersection of the pieces' solutions). The full maths is in `canyon/CANYON_LM.md` and `canyon/STARTS_MATH.md`.

All runs used d256 × 4-layer byte LMs on the GPU, with a d384 × 6 teacher. "Closes" means the share of the gap to training on everything (the union) that the join closes.

| Test | Result | Verdict |
|---|---|---|
| canyon.py: "100% sure" (hard) targets, curvature-weighted merges, widths 128–512, distance sweep | merges close −33% to +54%; the union closes 62–99%; wider doesn't help | **fails** |
| canyon_kd.py: the same with teacher targets (squared error on teacher scores), 2 seeds | **closes 67–76% from a pretrained start and 83–87% from scratch**, against ≈ 0% (pretrained start) and 32–47% (scratch) with hard targets; teacher-KL loss only reaches 0–14%. Plain average ≈ curvature merge | **mechanism holds**: consistent targets plus a loss whose valley walls don't flatten. But the pieces were tiny, so even the union got worse on new text |
| canyon_starts.py: 2,000-step pieces from identical, partly different, fully different and different-pretrained starts; 6 join methods + rounds | every one-shot join of different-start models is **worse than one piece alone** (4–6 vs 2.2–2.9 bits per byte), even after neuron alignment. Alignment does beat plain averaging (4 pieces, fully different: 30% → 69–79% of the misfit removed). From the same pretrained start, the average ≈ one piece. Drift-correction rounds are best (2.28 vs 2.21 single, different pretrained starts) but never reach the union (2.05) and cost more compute | **fails** as a cheaper way to train |
| Distance laws (12 conditions) | midpoint barrier ∝ distance^**4.7–5.0** (R² 0.90–0.98); merge failure ∝ distance^**3.1** (R² 0.92) | new measured law |
| merge_lab.py (CPU, same saved models): why? | a general linear map stitches the two models 4–8× better than the best neuron permutation, but even it explains only ≈ 60% of the middle layers (R² U-shaped: 0.99 at the input, 0.6 in the middle, 0.96 at the output). The models share 98–99% of their *variance*, but not the directions their weights *read* | **diagnosis**: the features differ, not just their order |
| Exact join into a bigger network (direct sum with transported norms) | exactly equals the ensemble (error 2·10⁻⁷), from any starts; 4 pieces = training together from scratch (2.10 vs 2.10). Zipping to 1.5× width keeps most of it (2.30 vs single 2.24, ensemble 2.18). Zipping to 1× is lossless only for same-start models | holds, at 1.5–4× the size |
| Joined network + 1,000 steps of joint training vs single and union (GPU, same batches) | bits per byte, different pretrained starts / different random starts / 4 pieces: single 2.155 / 2.695 / 2.137; **bigger join 2.088 / 2.485 / 2.048**; same-size merge 2.326 / 2.793 / 2.779; union 2.055 / 2.438 / 1.969. The bigger join closes 53–82% of the single → union gap | **mixed**: beats any single or same-size model, never beats training together, 1.5–4× size |
| Shared information? (nonlinear translators between the two models' states) | a nonlinear map explains 85–98% of model B's state from model A's (linear: 65% in the middle); stitching through it is nearly lossless | **yes, shared but encoded differently** |
| "Translate, then combine" at the same size (pull states toward the average of A and translated B, plus ensemble distillation, 1,000 steps) | 2.163 / 2.678 vs output-only distillation 2.151 / 2.670 and the anchoring control 2.155 / 2.674 | **fails**: the translation adds nothing at the same size |

**Bottom line so far.**
- **Merging same-size models from different starting points doesn't work on transformers.** The obstacle is that the models learn *different features* in the middle layers, not a symmetry we failed to undo.
- **Joining into a bigger network is exact**, and the healing test now checks whether that bigger network plus a little joint training beats training together.

---

# Part 4: what the literature says

| Our finding | Closest published work | New? |
|---|---|---|
| Nonsense-input teaching works | Krishna et al. 2020, "Thieves on Sesame Street" (random word queries copy BERT); data-free distillation (NAYER 2024 and others) | No. Our vocabulary-size trend and GPT-2 cost numbers are details. |
| Knowledge fits in a compact core; exact at the hidden size | Softmax bottleneck; Finlayson et al. 2024 and Carlini et al. 2024 (the logit "image" reveals the hidden size) | No |
| Sphere token and hidden vectors help | nGPT (Loshchilov et al., ICLR 2025: 4–20× fewer steps); spherical knowledge distillation (Guo et al. 2020) | No |
| Skill changes are near-orthogonal; fixed merges fail; learned coefficients work | Ilharco et al. 2023 (task arithmetic); TIES; AdaMerging (Yang et al., ICLR 2024) | Per-neuron learned mixing is a finer variant |
| Wave (Fourier) number features, helix starts | Grokking Fourier circuits (Nanda et al. 2023); helix number features in LLMs | Mostly known; the 20× over GPT-2 embeddings is a nice data point |
| Group representations and abstraction | Chughtai et al. 2023, later disputed (coset circuits) | No |
| Data mixing by skill | Curriculum and skill-mixing papers (e.g. Skill-it) | Known direction |
| **A sphere teacher is easier to copy through few patterns** | Nothing found | **Possibly new; W1 decides** |

**Sources:**
- [Krishna et al. 2020](https://arxiv.org/abs/1910.12366)
- [NAYER](https://arxiv.org/pdf/2310.00258)
- [Finlayson et al. 2024](https://arxiv.org/abs/2403.09539)
- [Carlini et al. 2024](https://arxiv.org/abs/2403.06634)
- [nGPT](https://arxiv.org/abs/2410.01131)
- [Spherical KD](https://arxiv.org/abs/2010.07485)
- [Task arithmetic](https://arxiv.org/abs/2212.04089)
- [AdaMerging](https://arxiv.org/abs/2310.02575)
- [Chughtai et al. 2023](https://arxiv.org/pdf/2302.03025)
- [RdimKD](https://arxiv.org/pdf/2312.08700)
- [TopKD](https://arxiv.org/html/2508.04539v1)

---

# Part 5: running notes

- **Crashes:**
  - G3's GPU faults (hipErrorLaunchFailure) happened only while another GPU job ran.
  - The PC's unexpected shutdown on 13 Dec happened while two GPU jobs overlapped. Windows recorded no bugcheck code, so a power or other cause can't be ruled out.
  - Since then: strictly one GPU job at a time, a sequencer that checks the GPU is free, and a heat guard that pauses at 88 °C. Typical temperatures are 60–70 °C.
- **Nothing outside `C:\ttl` was changed.**
  - The friend's Pause and Stop buttons (`ttl_control.py`) were extended to cover the add-on experiments too.
  - The full-profile reruns were skipped by the user's choice.
