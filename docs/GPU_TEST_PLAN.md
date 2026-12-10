# GPU test plan

Which hypotheses from the CPU study still need testing, which do not, and the exact conditions for each GPU test.
Everything runs from `gpu/` with `bash run_suite.sh [TESTS] [PROFILE]`, or from `gpu/colab_suite.ipynb` on free Colab.
Results land in `gpu/results/`, and `python analyze_suite.py` writes `results/SUITE_SUMMARY.md` with a verdict per kill criterion.

## 1. All hypotheses: test or not

| # | Hypothesis | CPU result | GPU test? | Why |
| --- | --- | --- | --- | --- |
| H9 | Feeding the skills/flavours not yet learned saves steps | Held: 26% fewer steps, 5/5 seeds; gone on real text | **Yes: G2 and G1** | The strongest result; needs scale and real text |
| H18 | Complex numbers help training | Held on mod-59 (about 3x); none in the transformer on worked addition | **Yes: G4, G5, G6** | Untested middle ground: transformers on cyclic tasks (G4: complex block; G5: complex end to end; G6: how to parametrise) |
| H19 | Weights a chip multiplies for free (shift / swap) train as fast as float | Small net: complex yes, real power-of-two 3x slower. Transformer: shift-only complex as fast or faster than every float model on mod-97 (1000-1250 steps to 95%), but ~1.4x slower than real on plain addition; 2-bit complex beats ternary on mod-97, ties on plain | **Yes: G8, G9** | Rotation-task result is clear; the general claim is tested on real text in G10 |
| H17 | All-skill models can be built from single-skill models | Per-neuron mixing works 5/5; attention holds a shared reader | **Yes: G3** | Only matters if it holds on a real pretrained LM |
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
| CPU result (p 59, 3 seeds, no penalty) | collapse at 100: 600-700 (measured), 700-800 (random), 700 (weakest); at 300: 900-1000 / 1000-1100 / 1100; at 1000: 1600 / 1700-1900 / 1800-1900; free 3300-4900. So locking into ANY few waves early does most of the work, the measured waves add about 10%. Width (output penalty on): fails below d = 8-12 (d 2-6 stall at 9-91%). PSK with mirror readout: QPSK 1000, 8-PSK 700-1400, 16-PSK 1000-1200, 8-APSK 700-800 (float 700-1200). Probes: 96.5-99.7% of logit variance is a function of (a + b - c) mod p (untrained 0), the output uses the same 5 frequencies as the embedding (5 of 5), peak at the answer; the shift is closer to a rotation than untrained (unitarity error 0.8-1.05 vs 2.2-2.7) but not exact |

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
| CPU result (d 128, 2 layers, 2 seeds) | free 59% / 60% after 8000 steps (never 95%); helix-init 95% at 500, 99% at 500-750 on both seeds; helix-lock 15% (one seed); collapse at 500 to 10 waves 70% / 75% (it kept only the slowest waves; the period-10 wave forms later: spectral bias); sphere 72% (one seed) |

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

## 3. Running it

### Run order for free Colab (large-language-model tests first, then the other modalities, then the rest)

| Order | Notebook cell / command | What it decides | Approx. T4 time |
| --- | --- | --- | --- |
| 1 | `G17 G16` | LLM baseline: wave (helix) number embeddings vs pre-trained GPT-2 embeddings vs from scratch, adaptive collapse; geometry of real LLMs (GPT-2, Pythia over training, Qwen) | 2-4 h |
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
| Everything fails | The CPU results were small-model effects | Report them as such; the negative results still stand |
