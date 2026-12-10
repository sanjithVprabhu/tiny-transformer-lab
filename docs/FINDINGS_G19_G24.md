# Findings: adaptive collapse, the frequency tuner, cross-modal runs, anti-training (G15-G24, CPU)

All runs on 2 CPU cores, small models, 1-5 seeds. Raw results: `cpu_lab/runs_g19_g24/` (one folder per run, `final.json`),
the table view: `cpu_lab/runs_g19_g24/CPU_SUITE_SUMMARY.md`. Every test below is in the GPU suite (`gpu/run_suite.py`,
G21-G24 added), with conditions and kill criteria in [GPU_TEST_PLAN.md](GPU_TEST_PLAN.md).

## What held

| Finding | Evidence (CPU) | Closest prior work | Novelty |
| --- | --- | --- | --- |
| **Frequency tuner for number tokens.** Embedding = free table + cos/sin of a few frequencies that are themselves trained ("dials") | Numbers 0-520 as tokens, a + b: 99% in 250 / 750 / 2000 steps (3 seeds); from scratch never reaches 95% in 8000; hand-built LLM helix 500-750. Frozen random dials 250 / 2000; helix periods kept as dials 250 / 500 | FoNE (fixed Fourier periods, ICLR 2026); random Fourier features; FANformer; observations of period 2/5/10 features in LLMs | Moderate: learnable-period number embeddings with readable dials |
| **Dials lock onto the hidden frequency.** On a + b mod p the dials end exactly at p/k | 11.80 = 59/5, 7.38 = 59/8, 6.57 = 59/9, 10.78 = 97/9, 7.46 = 97/13; often all dials on one value (synchronisation) | learnable frequencies in SIREN / Fourier features | Interpretability result |
| **Anti-training on a structured skill.** A student that only copies the parent's answers on nonsense learns the skill | 91% / 93% with the parent's starting weights, 91% / 93% with different ones, vs 22-25% from right answers at 1500 steps; junk + right answers 99.97%. Softer real answers (temperature 4) do not help (22-26%), so the inputs matter, not softer targets | dark knowledge (Hinton 2015), arbitrary-transfer-set distillation (Nayak 2021), subliminal learning (Cloud et al. 2025, needs a shared start) | Partly new: works without a shared start; the coverage analysis below |
| **Coverage is the active ingredient.** Which nonsense works | random token soup 93.5%, numbers only 8%, out-of-range sums 3%, broken order 1.5%; on text the mixed junk 1.81 beats bytes 2.17, scrambled words 2.21, word salad 2.49, random letters 3.77, a made-up language 5.1. Transfer vs coverage: rank correlation 0.8 (numbers), 0.83 (text) | - | New analysis |
| **The wrongness signal is a few dozen modes** | copying only the top 4 / 16 / 64 principal directions of the parent's answers: numbers 6% / 77% / 91% (all: 91%); text 3.90 / 2.59 / 1.84 bits per byte (all: 1.81) | PCA / low-rank distillation | New analysis |
| **Stacking helps on grokking tasks** | mod 59 / 97, steps to 99%: free 3300-4900 / 1300-1600; sphere + measured collapse at step 100: 400 / 400; + power-of-two weights 500-600 / 300; golden-rule (gradient-driven) collapse at step 50: 500 / 400; tuner + sphere p 97 400-900 on 5/5 | Fourier-init + sphere for grokking (2026), sparse-Fourier regularisation | Incremental |
| **Waves rescue cheap weights** | power-of-two weights: free embedding 3700-3800 / 1800 steps; inside ring waves 1300 / 1300 | - | Small |
| **Adaptive collapse needs a floor** | aggressive collapse to 1 wave: mod 97 85%, LLM numbers 0.7%; floor of 3 waves: 100% at 900. One wave = a wide interference peak (one-slit grating) | - | Small |

| **Noise modes are partly readable** (G25) | number parent: 4-5 of the top 16 modes are its parity / period-5 / period-10 clocks; text parent: modes read as vowels vs consonants, capitals, punctuation, real letters vs junk bytes | probing / interpretability of logits | Small, new angle: reading a model from how it is wrong |

## What did not hold

| Idea | Result |
| --- | --- |
| Tuner on **positions** in ordinary language | Beats a plain position table (1.47-1.50 vs 1.59-1.62 bits per byte, 3 seeds) but **not RoPE** (1.39-1.42); RoPE with learnable frequencies 1.40-1.41. No gain over the modern baseline |
| Anti-training **on English** | junk only 1.81 vs ordinary training 1.62 (parent 1.42); junk + real 1.61; it teaches, but not faster |
| Learning from where a weak model goes **wrong** | copying a 41%-accurate parent only where it is wrong: 22%; only where right: 23%; all: 23% |
| "Wrongness is a small plane, so easier to fit" as the cause | low dimension tracks transfer on text (rank corr. -0.71) but not on numbers (+0.5 / +0.9); coverage tracks both |
| A made-up language as nonsense | 5.14 / 4.80 bits per byte: no transfer to English |
| Pauli-style exclusion between dials | did not fix dials that all lock onto one frequency (mod 97: 44-98%) |
| Adaptive collapse for LLM number tokens | 95.5% at 8000 (keeps slow waves only; spectral bias), ring basis 81%, gradient-ranked 76%: the tuner wins outright |
| The readable clock modes carry the skill (G25) | removing the 8 clock modes (56% / 68%) hurts about as much as removing 8 non-clock modes of the same sizes (50% / 63%); random removal (mostly small modes) barely hurts (85% / 92%). Transfer tracks mode size, not readability |
| "The dials discovered base 10" | retracted: the number task has no decimal structure, so dials near period 10 there are not evidence of decimals |

## Cross-modal suite (G20, d 64, offline generated data)

Text: sphere 2.27 bits per byte vs base 2.81 (one seed). Generated video and audio are solved by every arm (100%), so only
the GPU run with moving MNIST and Speech Commands is informative. Learned text positions lie on a line; adaptive collapse
makes position geometry cleaner (more power in 10 waves) without changing accuracy.

## What the GPU runs must decide

1. **G21 at scale**: tuner number embeddings vs FoNE-style fixed periods, the GPT-2 pretrained rows and from scratch, 3+ seeds, d 768.
2. **Tuner on real text with numbers** (prices, dates, arithmetic in sentences): the claim that matters for LLMs.
3. **G22 / G23 with a strong parent** (G23 full profile: d 384, 6 layers, 20k parent steps): does anti-training on language catch up when the parent is good?
4. **RoPE comparison is already in G23**; any positional claim must beat it.
