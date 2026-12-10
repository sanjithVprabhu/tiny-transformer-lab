# GPU test plan

Which hypotheses from the CPU study still need testing, which do not, and the exact conditions for each GPU test.
Everything runs from `gpu/` with `bash run_suite.sh [TESTS] [PROFILE]`, or from `gpu/colab_suite.ipynb` on free Colab.
Results land in `gpu/results/`, and `python analyze_suite.py` writes `results/SUITE_SUMMARY.md` with a verdict per kill criterion `results/COST_REPORT.md` (time, memory, tokens per second, energy and cost of every run, and the inference table), and `results/PREDICTIONS.md`, the pre-registered predictions of [GPU_PREDICTIONS.md](GPU_PREDICTIONS.md) checked against the runs.

## 1. All hypotheses: test or not

| # | Hypothesis | CPU result | GPU test? | Why |
| --- | --- | --- | --- | --- |
| H9 | Feeding the skills/flavours not yet learned saves steps | Held: 26% fewer steps, 5/5 seeds; gone on real text | **Yes: G2 and G1** | The strongest result; needs scale and real text |
| H18 | Complex numbers help training | Held on mod-59 (about 3x); none in the transformer on worked addition | **Yes: G4, G5, G6** | Untested middle ground: transformers on cyclic tasks (G4: complex block; G5: complex end to end; G6: how to parametrise) |
| H19 | Weights a chip multiplies for free (shift / swap) train as fast as float | Small net: complex yes, real power-of-two 3x slower. Transformer: shift-only complex as fast or faster than every float model on mod-97 (1000-1250 steps to 95%), but ~1.4x slower than real on plain addition; 2-bit complex beats ternary on mod-97, ties on plain | **Yes: G8, G9** | Rotation-task result is clear; the general claim is tested on real text in G10 |
| H17 | All-skill models can be built from single-skill models | Per-neuron mixing works 5/5; attention holds a shared reader | **Yes: G3** | Only matters if it holds on a real pretrained LM |
| H20 | A model can tune its own frequencies (learnable wave "dials" in the embedding) | Mod-p: dials lock exactly onto task frequencies p/k (11.80 = 59/5, 10.78 = 97/9); LLM numbers: 99% in 250-2000 steps (free never reaches 95%; helix-init 500-750); frozen random dials as fast on 1 of 2 seeds. On English positions learnable frequencies tie RoPE (1.40-1.41 vs 1.39-1.42 bits/byte, 3 seeds): no gain over the modern baseline | **Yes: G21, G23 positions** | Most promising lead for number tokens; needs scale and real text with numbers |
| H21 | "Absurdity anomaly" / anti-training: a student learns a parent's skill by copying only its answers on nonsense | Numbers: junk-only 91-94% vs 22-25% for right answers (both seeds, shared or different start); junk + labels 99.97%. English text: junk-only teaches (1.81 bits/byte) but less than ordinary training (1.62); a made-up language barely teaches (5.1) | **Yes: G22, G23** | Strong on a task where the parent is certain; the text result decides its practical value |
| H22 | The parent's wrongness lives on a small "plane" (few noise modes) | Copying only the top 16 of 521 noise modes gives 77% (top 64: 91% = all; top 4: 6%); text: 16 modes 2.59, 4 modes 3.90 bits/byte; transfer tracks how much input space the nonsense covers (rank corr. 0.8-0.83); low-dimensional wrongness helps on text only | **Yes: G24** | Mechanism question; cheap |
| H23 | The noise modes are readable, and the readable "clock" modes are what carry the skill | Readable: 4-5 of the top 16 number modes are parity / mod 5 / mod 10 clocks (R^2 0.71-0.93); text modes read as vowels vs consonants, capitals, punctuation. But removing the 8 clock modes (56% / 68%) hurts no more than removing 8 non-clock modes of the same sizes (50% / 63%): size, not clock-ness, carries the transfer | **Yes: G25** | Cheap; tests whether reading modes tells us what matters |
| H11 | RL/bandit control of training | Failed (0/5) | Inside G2 only (the `hedge` arm, as a negative control) | Cheap to include; not a test of its own |
| H10 | Predict a task's direction without training | Works on regular families only | Later (optional) | Needs a family of many related fine-tunes; design after G3 |
| H3, H4 | Shadow on a few axes; small information budget | True in hindsight; axes not findable early | No | Needs a new idea for finding axes early, not more compute |
| H1, H2, H8 | Normal modes; connected solution families; saddle plateau | Explained / confirmed | **Measured: G11** | Understanding, not a speed-up: curvature over training and a slice of the surface; G3 re-checks connectivity for free |
| H5 | The network is basically linear | Refuted | No | |
| H6 | One-block extrapolation | Refuted | No | |
| H7 | Butterfly amplification | Refuted | No | |
| H12 | Cheaper backprop by dropping ingredients | Mostly refuted (only lazy-2, unstable) | No | |
| H13 | The loss shape can be swapped | Refuted | No | |
| H14 | Each weight converges by its own law | Refuted: settling is collective | No | |
| H15 | Per-weight speed-up / damping | Refuted | No | |
| H16 | The click can be predicted early | Refuted beyond the learning rate | No | |

## 2. Conditions for each test

### G1: real-text mixing with a reference model (`mix_text.py`, `run_all.sh`)

| Item | Setting |
| --- | --- |
| Question | Does excess-loss or plateau-aware mixing reach a target loss sooner than uniform on real text with noise and redundancy? |
| Data | prose, code, maths (target), random bytes (unlearnable), one repeated paragraph (learnable then useless); `prepare_data.py` (`--local` needs no download) |
| Model | byte-level GPT: small 11M (colab), medium 85M (full) |
| Arms | uniform, loss, hybrid, gated, excess (DoReMi-style), plateau (new); a short uniform reference run first |
| Training | AdamW 6e-4, warm-up 200, cosine; batch 64, context 256; 5,000 steps (colab) / 20,000 (full); weights re-set every 50 steps, floor 3% |
| Seeds | 3 (colab) / 5 (full) |
| Metric | steps to reach uniform's final target loss; final target loss; share of batches on noise and repeat |
| Kill criterion | plateau or excess reaches uniform's final loss at least 15% sooner on most seeds without ending worse; otherwise mixing does not transfer to real text at this scale |

### G2: mixing on the seven skills at scale (`mix_skills.py`)

| Item | Setting |
| --- | --- |
| Question | Does the CPU result (hybrid 26% fewer steps) hold for models 60-500x bigger, and does a plateau-aware rule beat it? |
| Data | the 7 CPU skills (add, add3, reverse, sort, digit sum, affine lookup, swap), 3,000 items each; 100 unseen test items per skill; optional unlearnable noise flavour |
| Model | byte-level GPT trained from scratch: small 11M (colab), medium 85M (full) |
| Arms | uniform, loss, hybrid, gated, hedge (negative control), plateau (new); noise condition: uniform, hybrid, gated, plateau |
| Training | AdamW 1e-3, warm-up 200, cosine over 6,000 steps, batch 128; weights re-set every 25 steps, floor 3% |
| Seeds | 3 (colab) / 5 (full) |
| Metric | steps until all 7 skills are at or above 90% (checked every 100 steps); step each skill finishes; batch shares |
| Kill criterion | hybrid at least 15% fewer steps than uniform on most seeds; if not, the CPU result was a small-model effect |

### G3: merging skill fine-tunes of a pretrained LM (`merge_lm.py`)

| Item | Setting |
| --- | --- |
| Question | On GPT-2, do fixed merges fail, does learned per-neuron mixing recover an all-skill model, and is attention the key part? |
| Data | the same 7 skills, tokenised with GPT-2's tokenizer; loss on answers only |
| Models | GPT-2 124M (colab), GPT-2 medium 355M (full; needs a GPU with more than 16 GB) |
| Fine-tunes | 1 all-skill model (4,000 steps) and 7 single-skill models (1,500 steps each), AdamW 1e-4, batch 32; seeds 0 and 1 (seed 1 is used for the same-skill connectivity check) |
| Fixed merges | sum, mean, x0.3/0.5/0.7, TIES; straight paths add-all, add-sort, add-add(seed 1) |
| Learned mixing | granularities: tensor, neuron, attention-only, MLP-only, early layers, late layers, random directions (control); Adam 0.02, 3,000 steps |
| Knock-outs | on the neuron mix: remove one skill from attention, then from MLP, and test every skill; neuron selectivity |
| Metric | accuracy per skill; step all skills reach 90%; worst skill at the end |
| Kill criterion | attention-only clearly better than MLP-only (worst skill at least 5 points higher), and neuron mixing beats random directions; otherwise the shared-reader explanation does not transfer |

### G4: complex multiplication on cyclic tasks (`complex_cyclic.py`)

| Item | Setting |
| --- | --- |
| Question | Does a complex-multiply feed-forward block help a transformer when the task is a rotation? |
| Tasks | modadd (a+b mod 97), clock arithmetic, weekday arithmetic (full only), plain 3-digit addition (control) |
| Model | byte-level transformer, width 256, 4 layers, 4 heads; feed-forward parameters matched |
| Feed-forward | gelu, swiglu (full only), bilinear (control), cglu (complex) |
| Training | AdamW 1e-3, weight decay 0.1 (plus 1.0 on modadd, seed 0), batch 256, up to 20,000 steps |
| Seeds | 3 (colab) / 5 (full) |
| Metric | steps until test accuracy reaches 99% (checked every 250 steps) |
| Kill criterion | cglu needs at most 0.67x gelu's steps on modadd or clock, and shows no gain on plain addition |

### G5: a fully complex transformer (`complex_full.py`)

| Item | Setting |
| --- | --- |
| Question | Does a transformer that is complex from the embedding to the last layer (real logits only) learn cyclic tasks faster than a real transformer with the same number of real parameters, and break even on non-cyclic ones? |
| Prior work | Complex word embeddings with position in the phase (Wang et al., ICLR 2020); complex transformer building blocks (Eilers & Jiang 2023: on par); complex LLMs (iFairy 2025); complex-attention transformers (ComplexFormer 2025, Phase-Coherent Transformer 2026). None isolates cyclic vs non-cyclic structure under parameter matching. |
| Architectures | real-swiglu and real-gelu (standard GPT, learned positions); cplx-rope-cmul (complex RoPE, complex-multiply feed-forward); cplx-phase-cmul (Wang-style phase positions); cplx-rope-split (control: activation never mixes real and imaginary parts) |
| Complex blocks | complex RMSNorm; attention scores Re(q . conj k), real softmax, complex values; logits = Re(W h) |
| Matching | complex width chosen so the count of real numbers is within a few percent of real-swiglu (slightly below it, which is conservative against the complex model) |
| Tasks | modadd (a+b mod 97), weekday, clock (full only), plain 3-digit addition (control) |
| Training | width 256 real (colab) / 384 (full), 4 layers, 4 heads; AdamW 1e-3, weight decay 0.1, batch 256, up to 20,000 steps; complex models run in fp32 |
| Seeds | 3 (colab) / 5 (full) |
| Metric | steps until test accuracy reaches 99% (every 250 steps); wall time too, since a complex step costs about 2x |
| Kill criterion | best complex model needs at most 0.67x real-swiglu's steps on the cyclic tasks and at most 1.25x on plain addition |

### G6: parametrising the complex embedding (`polar_param.py`)

| Item | Setting |
| --- | --- |
| Question | Does writing embeddings as r e^{i theta} (polar), as a magnitude plus a direction, or as a pure phase learn faster than a + ib? |
| Network | the CPU study's complex z^2 network on a + b mod 59 (where complex beat real about 3x) |
| Arms | cart, polar, unit (r times a unit direction: no wrap-around), phase (e^{i theta} only) |
| Seeds | 5; up to 20,000 full-batch steps; runs in minutes on any GPU or CPU |
| Metric | steps until 99% test; magnitude spread and share of near-zero magnitudes (polar's weak point) |
| Kill criterion | a parametrisation is worth keeping if it is faster than cart on most seeds |

### G7: conditions that complex numbers supply (`complex_math.py`)

| Item | Setting |
| --- | --- |
| Question | Do the extra mathematical conditions of complex numbers, used as constraints on the weights, speed up learning? |
| Arms | C (complex baseline); C-conj (readout = conjugate of the input embedding: the output side is the mirror of the input side); C-same (same tying without the conjugate, control); R and R-tied (real controls); R-four (real embedding stored as half its Fourier spectrum, the other half its conjugate mirror); R-four-L1 (plus pressure towards few frequencies); C-phaseW (weights of fixed size, only angles learned) |
| Task | a + b mod 59 and mod 97, 40% of pairs for training; full-batch AdamW, weight decay 1.0 |
| Penalty | each arm with and without the output-size penalty (0.1), the strongest baseline so far |
| Seeds | 5 |
| Metric | steps to 99% test accuracy; real parameter count |
| Kill criterion | a condition is worth keeping if it beats its own control (C-conj vs C-same, R-four-L1 vs R) on most seeds, with the penalty on |

### G8: cheap-arithmetic weights (`cheap_math.py`)

| Item | Setting |
| --- | --- |
| Question | Can every weight be a number a chip multiplies for free (bit shift, sign flip, swap of real and imaginary parts) without costing training steps? |
| Arms | R float; R-pot (sign x 2^e, e in [-7, 0], 4 bits: multiply = shift); R-tern ({-1, 0, +1}, BitNet-style); C float; C-fairy ({+-1, +-i}, iFairy-style: multiply = swap + sign); C-pot4 (2^e x i^k: shift + swap); C-potri (real and imaginary parts each 0 or +-2^e: 4 shifts + 2 adds); each complex arm also with the conjugate-mirror readout (C-conj-*) |
| Training | full-precision shadow weights, rounded in the forward pass, gradient passed straight through the rounding; one float scale per tensor |
| Task | a + b mod 59 and mod 97, as G7; each arm with and without the output-size penalty (0.1) |
| Seeds | 5 |
| Metric | steps to 99% test accuracy; bits per weight |
| Kill criterion | a rounded arm is worth keeping if it reaches 99% within 1.5x its float control's steps on most seeds |

### G9: G8's cheap weights inside the transformer (`complex_full.py --wq`)

| Item | Setting |
| --- | --- |
| Question | Do multiplier-free weights still train well inside a transformer, and on a task that is not a rotation? |
| Arms | complex: potri (real and imaginary parts each 0 or +-2^e: shift-only), fairy ({+-1,+-i}), fairy2 (iFairy's two scales), pot4 (2^e i^k); real: pot (power-of-two), tern (BitNet-style ternary). Scope `all` (every matrix and embedding rounded) or `blocks` (embeddings and output head stay float, as in BitNet and iFairy) |
| Controls | the G5 float models: cplx-rope-cmul and real-swiglu |
| Tasks | modadd (rotation), plain addition (not a rotation), weekday |
| Seeds | 3 |
| Metric | steps to 99% and to 95% test accuracy |
| Kill criterion | a rounded complex model is worth keeping if it reaches 95% within 1.5x of its float control on most seeds, and on plain addition within 1.5x of real-swiglu; the 2-bit comparison is fairy2 against real tern (blocks scope) |
| CPU result (d 64, 2 layers) | modadd, steps to 95%: shift-only complex (blocks) 1000/1000/1250 vs complex float 750/2250/2250, real float 1500-2750, real pot 1250-2250, real ternary 2750-3500 (never 99%). plain: shift-only complex 1500-1750 vs real float 750-1750 and real pot (blocks) 1000-1250. 2-bit: fairy2 beats ternary on modadd (1500 vs 3250 to 95%), ties on plain. Rounding the embeddings and head too breaks {+-1,+-i} (51-88%). Weekday: no model passes |

### G10: cheap weights on real text (`text_cheap.py`)

| Item | Setting |
| --- | --- |
| Question | The iFairy question at small scale: on real text, does a 2-bit complex model beat a ternary real one, and does shift-only complex beat power-of-two real? |
| Model | byte-level transformer (vocab 256) from G5; colab d 256, 4 layers, context 128, 5000 steps; full d 384, 6 layers, context 256, 20000 steps; complex width matched by parameter count |
| Arms | real float; real ternary (BitNet-style); real power-of-two; complex float; complex {+-1,+-i} with iFairy's two scales; complex shift-only (parts each 0 or +-2^e). Block weights rounded; embeddings and output head stay float |
| Data | prose + code + maths from `prepare_data.py` (real data from Hugging Face, or `--local`) |
| Seeds | 3 (colab), 5 (full) |
| Metric | validation bits per byte per domain, every 250 steps |
| Kill criterion | the complex cheap arm is worth pursuing if its mean bits per byte beats its real rival (fairy2 vs ternary, potri vs power-of-two) on every seed |

### G11: loss-surface shape (`landscape.py`)

| Item | Setting |
| --- | --- |
| Question | What does the valley look like, and is it shaped differently for rounded complex weights on a rotation task vs plain addition? |
| Measures | every 250 steps: steepest curvature (top Hessian eigenvalue by power iteration), total curvature (Hutchinson trace), their ratio, gradient length, test accuracy; at the end a 15 x 15 slice of the surface around the final weights, through the rounded forward pass |
| Arms | real float, real power-of-two, complex float, complex shift-only; tasks mod-97 and plain addition |
| Seeds | 3 |
| Use | descriptive (no kill criterion): read curvature against the plateau and the click, and compare valley width across arms |

### G12: physics / wave-function constraints (`physics_wave.py`)

| Item | Setting |
| --- | --- |
| Question | Do "keep it in a band / on a surface" rules from wave physics speed up learning? Does the boundary condition have to match the task? |
| Arms | R (free); ring-L1 (embedding = waves on a ring, periodic boundary, + few-waves pressure); box-L1 (standing waves with fixed ends, same pressure: wrong boundary for a ring task); band-low (only the 8 lowest ring frequencies); kinetic (Schrodinger kinetic-energy / smoothness penalty); wave-init (starts as waves, then free); sphere (embeddings normalised to length 1, one learned scale); unitary (first weight matrix kept orthogonal); ring-sphere |
| Task | a + b mod 59 and 97; with and without the output-size penalty; 5 seeds |
| Metric | steps to 99% test; embedding snapshots every 100 steps for G14 |
| Kill criterion | a constraint is worth keeping if it beats R on most seeds |
| CPU result (p 59, 3 seeds, no penalty) | R 3300-4900; sphere 500-1000; ring-L1 800-900; band-low 900-1000; unitary 1700-1800; kinetic 1700-2100; box-L1 1700-2200; wave-init 2900-5000. With the output penalty R is 800 and only ring-L1 beats it (600); sphere becomes slower (1400-1700) and band-low fails |

### G13: wave priors on the transformer's digit embeddings (`physics_tf.py`)

| Item | Setting |
| --- | --- |
| Question | In the transformer, do the ten digit embeddings learn faster when written as waves on a ring (a carry wraps 9 to 0) or in a box, and do sphere-normalised embeddings (as in nGPT) help? |
| Arms | free, ring, box, sphere |
| Tasks | plain addition, a + b mod 97 (in digits) |
| Metric | steps to 95% and 99% test |
| Kill criterion | an arm is worth keeping if it reaches 95% sooner than free on most seeds |
| CPU result (d 64, 2 layers) | plain, steps to 95%: free 1000-1500, box 1000-1500, ring 1000-1250 (no clear gain); sphere fails (16-94%). mod 97: ring 1000 / 2000, box 1250 / 2750, free 2250 / 2250, sphere 2000 / 3250. Free digit embeddings end on a line in numeric order (line fit 0.84-0.96), not a ring |

### G14: embedding geometry (`embed_geometry.py`)

| Item | Setting |
| --- | --- |
| Question | Do embeddings lie on a surface (a sphere, a ring, a torus), are they waves along the token order, and does that geometry form before the click? |
| Measures | spread of distances from the centre (0 = one sphere); dimensions used (participation ratio); share of the pairwise-distance pattern explained by circular distance (ring) or linear distance (line) in token order; share of power in the 5 strongest waves; each against 200 shuffled token orders |
| Inputs | every saved table from G12, G13 and G10 (byte embeddings of text models, plus distance from centre against byte frequency) |
| Use | descriptive; output results/GEOMETRY.md and geometry_trajectories.json |
| CPU result | every trained small network ends on a sphere (distance from centre varies 1-4%); without the output penalty the numbers form rings (ring fit 0.92-1.0 vs about 0 shuffled), and the ring fit rises steadily long before the click (ring fit at step 1000 vs click step: rank correlation -0.86, n = 14); with the penalty the solution is not ring-shaped. Text model: digits lie on a line in numeric order, letters show no alphabet order, frequent bytes sit nearer the centre (rank correlation -0.44) |

### G15: waves read as physics (`physics_wave.py` collapse / width, `cheap_math.py` PSK arms, `quantum_probe.py`)

| Item | Setting |
| --- | --- |
| Questions | (a) "Measure then collapse": free embeddings until step S, then kept to their K = 5 strongest waves; is it the band or the choice of waves that helps (controls: 5 random, 5 weakest)? (b) Mode counting: each wave needs 2 dimensions; below what width does learning fail? (c) Phase grids: complex weights rounded to 8 or 16 directions (radio PSK) or directions x power-of-two lengths (APSK), against {+-1, +-i} (QPSK). (d) Probes: is the output an interference pattern in (a + b - c), using the embedding's own frequencies; is "add b" a rotation (unitary)? |
| Seeds | 5 |
| Kill criterion | collapse at step 100 or 300 beats free (R) on every seed; measured beats random on most seeds for "measurement" to matter |
| CPU result (p 59, 3 seeds, no penalty) | collapse at 100: 600-700 (measured), 700-800 (random), 700 (weakest); at 300: 900-1000 / 1000-1100 / 1100; at 1000: 1600 / 1700-1900 / 1800-1900; free 3300-4900. So locking into ANY few waves early does most of the work, the measured waves add about 10%. Width (output penalty on): fails below d = 8-12 (d 2-6 stall at 9-91%). PSK with mirror readout: QPSK 1000, 8-PSK 700-1400, 16-PSK 1000-1200, 8-APSK 700-800 (float 700-1200). Probes: 96.5-99.7% of logit variance is a function of (a + b - c) mod p (untrained 0), the output uses the same 5 frequencies as the embedding (5 of 5), peak at the answer; the shift is closer to a rotation than untrained (unitarity error 0.8-1.05 vs 2.2-2.7) but not exact. Adaptive collapse (the model drops waves that stay weak): gentle (90% cover, patience 3) 2200-2600 keeping 4-5 waves; aggressive (70%, 2) 1200-1400 keeping 1-2 waves; p 97 aggressive 800-1100, but one seed collapsed to a single wave and ended at 85% (one wave = a wide interference peak, like a grating with one slit; G21's floor of 3 waves fixes it) |

### G16: geometry of real pretrained LLMs (`llm_geometry.py`)

| Item | Setting |
| --- | --- |
| Question | Do GPT-2, GPT-2 medium, Pythia-160M and Qwen2.5-0.5B show the same geometry: all tokens on a sphere, frequent tokens nearer the centre, numbers on a helix (a line plus period 2 / 5 / 10 / 100 circles), days and months on rings? When during Pythia's training (steps 1k, 8k, 32k, 143k) does it form? |
| Use | descriptive; needs only downloads (no training) |

### G17: number tokens as waves in an LLM-style model (`llm_numbers.py`)

| Item | Setting |
| --- | --- |
| Question | In the single-token number setting of Zhou et al. (numbers 0-520, a + b with a, b <= 260), does a hand-built helix embedding give the same rescue as GPT-2's pre-trained embeddings, and does "collapse" (learn, then lock to the K strongest waves) help? Related: FoNE (Zhou et al., ICLR 2026) already shows Fourier number embeddings train much faster from scratch; helix-init / helix-lock reproduce that idea, collapse and the pretrained comparison are the new parts |
| Arms | free, pretrained (GPT-2 number rows), helix-init, helix-lock, collapse (K = 10 cosine waves at step 500), sphere |
| Size | colab: d 256, 4 layers; full: d 768, 6 layers, 12 heads; cpu: d 128, 2 layers |
| Metric | steps to 95% / 99% exact answers on 20% held-out pairs |
| Kill criterion | helix-init or helix-lock beats free on every seed; matching pretrained is the strong result |
| CPU result (d 128, 2 layers, 2 seeds) | free 59% / 60% after 8000 steps (never 95%); helix-init 95% at 500, 99% at 500-750 on both seeds; helix-lock 15% (one seed); collapse at 500 to 10 waves 70% / 75% (it kept only the slowest waves; the period-10 wave forms later: spectral bias); sphere 72% (one seed). Adaptive collapse (cosine basis): gentle 95.5% at 8000 (kept 9 slow waves, periods ~25-130, never the period-10 one); aggressive collapsed to 1 wave and failed (0.7%). See G21 for the tuner, which solves this |

### G18: inference benchmark (`infer_bench.py`)

| Item | Setting |
| --- | --- |
| Question | For every saved model: accuracy re-measured, weights checked to really be in their cheap set after export, parameter count, memory as fp32 and packed at the stored bit width, latency (batch 1), throughput (batch 256), greedy generation speed |
| Note | rounded weights run through float kernels, so speed equals the float models'; packed size is what a shift / swap engine would load |
| Output | results/INFERENCE.md, results/inference.json |

### G19: geometry across model types (`multimodal_geometry.py`)

| Item | Setting |
| --- | --- |
| Question | Which shapes do trained models of every kind hold? Learned position tables (a line, a ring, a 2-D grid for images, time + space for video), token tables (a sphere?), and the gap between modalities in CLIP (image vs text) and CLAP (audio vs text) |
| Models | gpt2 (LLM baseline first), ViT-B/16, DINOv2-small, CLIP ViT-B/32, TimeSformer, Whisper-tiny, CLAP; then G20's own trained models (results/g19_own) |
| Measures | line / ring / grid fit of the distance pattern against 100 shuffled orders, share of power in the 10 strongest cosine waves, spread of distances from the centre, dimensions used |
| Use | descriptive, downloads only |

### G20: the same experiment across modalities (`modal_suite.py`)

| Item | Setting |
| --- | --- |
| Question | Do the interventions that helped on arithmetic behave the same way for text (the LLM baseline, run first), images, video, audio and an omni model trained on image + video + audio together? |
| Data | text: prose + code + maths bytes; image: CIFAR-10 (generated shapes offline); video: moving MNIST digits, 8 directions (generated blobs offline); audio: generated sounds (colab) or Speech Commands, 10 words (full); omni: image + video + audio in one model |
| Arms | base; sphere (input tokens and positions on a sphere, nGPT-style); adaptive (position embeddings kept to the waves the model keeps using: adaptive collapse, 1-D / 2-D / 3-D cosine bases); pot (block weights power-of-two, shift-only) |
| Size | cpu: d 64, 2 layers, 2000 steps; colab: d 128, 4 layers, 6000 steps; full: d 256, 6 layers, 20000 steps |
| Metric | bits per byte (text) or test accuracy; steps to reach base's final value; position-embedding geometry (G19); speed and memory (G18) |
| Kill criterion | an arm generalises across modalities if it reaches base's final value sooner on most seeds in at least 3 of the 5 modalities |
| CPU result (d 64, 2 layers, 2000 steps, offline generated data, 1 seed) | text (bits/byte): base 2.81, **sphere 2.27**, pot 2.79, adaptive 2.83; image (generated shapes): base 94.8%, pot 96.8%, adaptive 94.9%, sphere 92.5%; video and audio (generated): 100% for every arm (too easy offline: only the GPU run with moving MNIST / Speech Commands is informative); omni: image part 95.0 / 95.5 (adaptive) / 91.3 (pot) / 89.2% (sphere). Learned positions: text positions lie on a line (line fit 0.67-0.88, z 260-380), image positions weakly on a grid; adaptive collapse keeps 4 (text) to 28 (video) waves and makes the position geometry cleaner (more power in 10 waves: 0.70-1.0 vs 0.27-0.90) |

### G21: combinations and the frequency tuner (`physics_wave.py` modifiers, `llm_numbers.py --arm tuner`)

| Item | Setting |
| --- | --- |
| Questions | (a) Do the things that each helped stack (sphere + adaptive collapse, golden-rule collapse, power-of-two weights inside a wave basis)? (b) The "frequency tuner": embeddings = a free table + a few waves with LEARNABLE frequencies (dials). Do the dials find the task's frequencies, and does it train faster? Controls: frozen random dials (random Fourier features), dials fixed at the LLM helix periods 2 / 5 / 10 / 100. (c) Adaptive collapse in a ring (Fourier) basis and ranked by gradient drive (golden rule: rate ~ \|<k\|dL/dE>\|^2) instead of size; a minimum number of waves (floor) against over-collapse |
| Seeds | 5 (small net), 3 (LLM numbers) |
| Kill criterion | the tuner beats free and helix-init on steps to 99% on most seeds; a combination beats each of its parts |
| CPU result, small net (steps to 99%, p 59 / p 97) | free 3300-4900 / 1300-1600. Sphere + adaptive 600-800 / 500 (one p97 seed over-collapsed to 1 wave: 89%). Adaptive + floor of 3 waves 1200-1400 / 900 (100%, fixes over-collapse). Golden-rule collapse at step 50: 500 / 400; measured collapse at 100 + sphere 400 / 400; + power-of-two weights 500-600 / 300; + ternary 1700-5000 / 1000 (92%). Ring waves + power-of-two weights 1300 / 1300 (vs real power-of-two alone 3700-3800 / 1800): the wave basis rescues cheap weights. Tuner (8 learnable dials, no free table) 300 / 2100 and 200 (p97); frozen dials 1400 / fail and 700. Dials lock exactly onto task frequencies p/k: 4 dials all at 11.80 (59/5), 7.38 (59/8), 6.57 (59/9), 10.78 (97/9), 7.46 (97/13). But when ALL dials lock onto one frequency the small net is stuck (4 dials, d 8: p 59 3/5 seeds reach 99%, p 97 1/5): the tuner's form of over-collapse. A Pauli-style exclusion between dials did not fix it (p 97: 44-98%, 1/5). Tuner + sphere is the robust small-net combination: p 97 400-900 on 5/5 seeds (free 1300-1600), p 59 400-3100. Tuner + power-of-two weights p 97 500-2400 (5/5), p 59 3/5 |
| CPU result, LLM numbers (d 128, 2 layers; steps to 95 / 99%) | free never 95% (59-60% at 8000); helix-init 500 / 500-750. Tuner, 16 learnable dials: 250/250, 750/750, 2000/2000 (3 seeds); frozen random dials 250/250, 1500/2000; helix dials frozen (persistent helix + free table) 250/500; learnable dials started at helix 250/250. Learned dials moved a lot (e.g. 16.6 -> 8.7, 151 -> 96) but this task has no base-10 structure, so the cluster near 10 is NOT evidence of decimals. Adaptive collapse: cosine basis 95.5% at 8000 (kept 9 slow waves; spectral bias), aggressive setting over-collapsed to 1 wave (0.7%); ring basis 81%; gradient-ranked 76% |

### G22: "absurdity anomaly", learning from a parent's junk (`absurd_distill.py`)

| Item | Setting |
| --- | --- |
| Question | (Sanjith's hypothesis) the weights that make a trained model right also make its junk on questions it knows nothing about, so copying its junk should transfer its skill. A student NEVER sees a right answer: it matches the parent's answer distribution (KL) on nonsense prompts only |
| Testbed | G17 number model; parent = helix-init (100% accurate); student = free arm |
| Arms | junk kinds: format (random tokens anywhere), ood (operands 261-520), swap ("a = b +"), noise (numbers only), junk (mix); references: labels (right answers), real (copying on real questions), real at temperature 4, junk + labels; student starts from the parent's initial weights (same) or not (diff, the subliminal-learning control); weak parent (41%): copy only where it is wrong / right / all; tuner student |
| Kill criterion | junk-only beats labels at equal steps on every seed with a different starting point |
| CPU result (1500 steps) | labels 22% / 25%; real copying 22% (T 4: 22% / 26%; diff start 28%); **junk 91% / 93% (same start), 91% / 93% (different start)**, format 93.5%, ood 3%, swap 1.5%, noise 8%; junk + labels 99.97% (95% at step 1200); junk at T 4 93%. Weak parent: wrong-only 22%, right-only 23%, all 23% (no effect). Tuner student: labels 100% at step 200; junk 89% |

### G23: the same at sentence level (`absurd_text.py`)

| Item | Setting |
| --- | --- |
| Question | Does copying a language model's answers on nonsense teach real English? |
| Testbed | byte-level GPT (causal transformer) on English prose (wikitext-103 when downloaded; Python docs offline); parent trained on real text; the student copies the parent's next-byte distribution at every position |
| Arms | bytes, letters (random letters in English frequencies), salad (real words in random order), shuffle (letters scrambled inside words), junk (mix); labels, real copying (T 1 and 4), junk + labels; same / different start |
| Metric | student's bits per byte on held-out real text (lower is better) |
| CPU result (d 128, 2 layers, ctx 64; parent 1.42 after 3000 steps; students 1500 steps) | labels 1.62, real copying 1.59 (T 4: 1.74), junk + labels 1.61; **junk only 1.81** (different start 1.92), bytes 2.17, shuffle 2.21, salad 2.49, letters 3.77. Junk teaches English without a single real sentence, but slower than ordinary training: the G22 gain does not carry over to language at this size. Positions (ordinary training, same 1500 steps): plain table 1.62 / 1.59 / 1.60, tuner dials 1.49 / 1.47 / 1.50, frozen random dials 1.50 / 1.47 / 1.49, **RoPE 1.39 / 1.40 / 1.42**, RoPE with learnable frequencies 1.40 / 1.41 / 1.41 (3 seeds). So on ordinary language the tuner's gain is only "waves beat a plain table", which RoPE already gives; learnable frequencies add nothing over RoPE. The tuner's value is on number tokens (G21), which RoPE does not touch |

### G24: anti-training, the shape of wrongness (`anti_probe.py`, `--pcs`, made-up language)

| Item | Setting |
| --- | --- |
| Questions | (a) Is a model's wrongness a small "plane"? Measure the parent's answers per prompt kind: entropy, confidence, effective dimension, share in the top 4 / 16 principal directions, input coverage; correlate with transfer. (b) "Noise modes": the student copies only the top K principal directions of the parent's answers (K = 4, 16, 64). (c) A made-up language (invented words and grammar) as the nonsense |
| CPU result | Numbers: top 4 modes (55% of variance) 6%, top 16 (94%) 77%, top 64 (99.9%) 91% = all; format junk 5% / 72%. Text: 4 modes 3.90, 16 modes 2.59, 64 modes 1.84 bits/byte (all modes 1.81). Transfer tracks input coverage on both (rank correlation 0.8 numbers over 5 junk kinds, 0.83 text over 6); low dimension of the wrongness helps on text (-0.71, the hypothesis' direction) but not on numbers (+0.5 / +0.9). Made-up language 5.14 / 4.80 (different start): no transfer. So: the signal of wrongness is a few dozen modes; the best nonsense is the most varied, not the most realistic |

### G25: what the noise modes encode (`mode_interp.py`, `absurd_distill.py --pc_drop`)

| Item | Setting |
| --- | --- |
| Questions | (a) Label each of the parent's top 16 noise modes: number model, against size, parity, mod 5, mod 10, mod 100 shapes over the answers (and the mode's strongest periods); text model, against byte classes (space, vowel, consonant, capital, digit, punctuation, newline); input side, which token or byte drives the mode. (b) Causal test: the student copies the top 64 modes with the 4 or 8 most clock-like (period 2 / 5 / 10) removed, against 4 or 8 random modes removed, and against 4 or 8 NON-clock modes of the same sizes (the fair control) |
| Kill criterion | modes matter "because of what they encode" only if removing the clock modes hurts more than removing size-matched non-clock modes on most seeds |
| CPU result (number parents d 128, 2 seeds; text parent d 128) | Readable: 4 / 5 of 16 number modes (parity 0.74-0.85, mod 10 0.45-0.81, mod 5 0.75-0.93); the largest mode (16-17% of the variance) is not explained by any label. Input side: no simple prompt property explains a mode (best: which token sits at position 4, eta^2 0.1-0.4). Text: mode 1 common English letters vs junk bytes, 2 punctuation / newline vs consonants, 3 lowercase vs capitals, 4 vowels vs consonants (R^2 0.39-0.42 for single classes). Causal test (top 64 modes, full = 91%): remove 4 clocks 75.5% / 81.8%, 4 random 86.3% / 91.4%, 4 size-matched non-clocks 73.1% / 74.6%; remove 8 clocks 55.7% / 68.3%, 8 random 84.8% / 91.7%, 8 size-matched 50.2% / 62.8%. Clock modes are not special: what the student loses tracks the size of the modes removed, not whether they are readable clocks |

## 3. Running it

### Run order for free Colab (large-language-model tests first, then the other modalities, then the rest)

| Order | Notebook cell / command | What it decides | Approx. T4 time |
| --- | --- | --- | --- |
| 0 | `G25` | What a model's noise modes encode, and whether its readable "clock" modes carry the skill (causal test with size-matched control) | 1-2 h |
| 1 | `G17 G21 G16` | LLM baseline: wave (helix) number embeddings vs pre-trained GPT-2 embeddings vs from scratch, adaptive collapse, the frequency tuner and combinations; geometry of real LLMs | 4-7 h |
| 1b | `G22 G23 G24` | Anti-training: learning from a parent's junk on numbers and on English sentences; noise modes; made-up language | 3-6 h |
| 2 | `G20 G19` | The same arms on text (first), image, video, audio and omni models; geometry of pretrained ViT, DINOv2, CLIP, TimeSformer, Whisper, CLAP | 5-8 h |
| 3 | `G2` | Does skill-aware data mixing still save steps at 100x the model size? | 3-5 h |
| 4 | `G9 G10` | Do cheap complex weights hold in a bigger transformer, and on real text? | 6-9 h |
| 5 | `G1` | Does mixing help on real text? | 4-6 h |
| 6 | `G4 G5 G6 G7 G8 G12 G13 G14` | Complex numbers, wave-physics rules, digit waves, embedding geometry | 8-12 h |
| 7 | `G15 G11` | Collapse (fixed and adaptive), width, phase grids, wave probes; loss-surface shape | 3-5 h |
| 8 | `G3 G18` | Merging GPT-2 skill models; inference benchmark of every saved model | 3.5-5.5 h |

Stop rule: if 1, 2 and 3 all fail their kill criteria, write up the results as they stand; the rest is optional.
Not on the GPU list: hypotheses already refuted on CPU (backprop ingredients, loss shape, per-weight control, early click prediction, one-block extrapolation), where more compute would not change the answer.

- **Free Colab (one T4, 16 GB):** open `gpu/colab_suite.ipynb`, run one cell per session in the order above. Results go to Google Drive and finished runs are skipped, so a disconnect costs only the run in progress. T4s have no fast bf16, so the scripts run in fp32 there automatically. Rough total: 35-55 T4-hours, so nine to fourteen sessions (Kaggle's 30 free hours a week covers it in about two weeks).
- **Kaggle (free, about 30 GPU-hours a week, 2x T4):** same commands; set `GPUS="0 1"` to use both GPUs for G1, G2 and G4.
- **A home / gaming NVIDIA GPU (Windows or Linux):** follow [HOME_GPU_SETUP.md](HOME_GPU_SETUP.md): install, `python check_env.py`, then `python run_suite.py`. The profile is picked from the card's memory.
- **A rented or lab GPU:** `bash run_suite.sh "G2 G9 G10 G1 G4 G5 G6 G7 G8 G11 G3" full`.
- Time estimates are rough; the first runs' logs give the real speed. `logs/` has one log per run.

## 4. What each outcome would mean

| Outcome | Meaning | Next step |
| --- | --- | --- |
| G2 holds, plateau arm wins | Skill-aware mixing scales, and modelling plateaus adds to it | Write up; compare with Aioli and Online Data Mixing on their benchmarks |
| G2 holds, G1 fails | Mixing helps when data has clear skills, not on smooth text domains | Build skill-labelled real data (e.g. task mixtures) for G1 |
| G3 holds | Merging by learned attention-neuron mixes is a cheap way to combine fine-tunes | Test on larger open models and real tasks |
| G4 holds on modadd and clock, not plain | Matching the block's maths to a task's structure is a real lever | Try complex blocks in models trained on time, date and periodic data |
| G8 holds for C-conj-potri or C-conj-fairy | Multiplier-free complex weights train as fast as float ones on cyclic tasks | Try the same rounding inside the G5 transformer; measure real speed with a shift/add kernel |
| G5 holds | A fully complex model is worth it where data is cyclic or positional | Scale up; test mixed real/complex models on real text with dates and times |
| G6 favours polar or unit | The parametrisation is part of the advantage | Use it in G5's embeddings |
| G21 tuner holds at scale | Learnable-frequency embeddings are a cheap fix for numbers in LLMs | Put them on number / date / time tokens of a real LM; read the learned periods |
| G22 holds, G23 fails | Junk transfer works where the parent is certain, not for language | Use it for data-free model copying on structured skills; study coverage-maximising nonsense |
| G23 holds at scale | Anti-training is a data-free way to pass on language skill | Compare with distillation on real text at equal compute |
| Everything fails | The CPU results were small-model effects | Report them as such; the negative results still stand |
