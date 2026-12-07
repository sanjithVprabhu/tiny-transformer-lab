# Handoff: learning the maths of the tiny transformer

Read this first in any new chat about Sanjith's ML maths sessions.

## Goal
Sanjith is learning the transformer end to end by taking his own trained model apart, neuron by neuron: deriving every
forward and backward equation by hand with the model's real numbers, then checking them. Later he builds the same model
in Rust (no autograd), so every number he derives becomes a golden value for his Rust code.

## How to teach (his preferences)
- Slow, teacher-style, Socratic. One step at a time; ask him to compute before revealing.
- Real numbers from the trained model at every step, never only symbols.
- Plain words and a picturable example before any jargon term.
- Visual diagrams when they help.
- He handwrites derivations and sends a photo or pastes from the explorer's "My working" box
  ("Copy for Claude to check" copies the exact step, position and neuron). Check line by line: what is right,
  what is wrong, why.
- Log every new concept in the Math & Theory Tracker: https://claude.ai/artifact/X1ugsGU2EyqXjfwF57VG6h
  (Concepts sheet: Concept | Status | Main group | Subgroup | What it is | Where it came up | Phase | Notes).

## Tools
- Explorer (interactive, every neuron's equation, forward/backward, practice mode, architecture map):
  https://claude.ai/artifact/JRma3A6R5LpAfn9jypLGVX
- Code, snapshots and results: https://github.com/sanjithVprabhu/tiny-transformer-lab
  - `cpu_lab/model.py` forward/backward (NumPy), `cpu_lab/tok.py` tokenizer, `cpu_lab/data.py` data formats
  - `cpu_lab/snap_3_rl.npz` = the trained model used in the explorer ("After RL")
  - To get exact numbers: clone the repo, then in `cpu_lab/`:
    `P = {k: v for k, v in np.load("snap_3_rl.npz").items()}`; `logits, cache = model.forward(P, ids)`;
    the cache holds every intermediate (X0, layers[l] with n1, Q, K, qr, kr, A, ... , XL).

## The model (22,624 parameters)
- Task: two-digit addition with worked reasoning, e.g. `47+38=` -> `7+8=15 carry 1 4+3+1=8 so 85`.
- Vocabulary 31 tokens (BPE with digits always single tokens; PAD 0, BOS 1, EOS 2; merges include " carry ", " so ").
- D = 32, 2 layers, 2 heads (16 dims each), SwiGLU hidden H = 64, RoPE base 10000, RMSNorm eps 1e-6, untied output.
- Weight convention: W is (out, in), applied as `X @ W.T`.
- Parameter names: `E`, `{l}.g1`, `{l}.Wq`, `{l}.Wk`, `{l}.Wv`, `{l}.Wo`, `{l}.g2`, `{l}.Wg`, `{l}.Wu`, `{l}.Wd`, `gf`, `Wout`.
- Block (pre-norm, Llama-style): n = RMSNorm(x)*g1 -> q,k,v -> RoPE(q,k) -> softmax(q k^T / 4, causal) -> W_O -> x += ;
  n2 = RMSNorm(x)*g2 -> SiLU(n2 Wg^T) * (n2 Wu^T) -> Wd -> x += ; final RMSNorm(gf) -> Wout -> softmax.
- Training: pretraining (addition facts), SFT with loss on the answer only, RL (GRPO). Accuracy 2.5% -> 93.5% -> 99.5%.

## Where the lessons are (as of 2026-12-07)
Problem `47+38=`, stage After RL. Tokens: pos 0 BOS(1), 1 "4"(9), 2 "7"(12), 3 "+"(4), 4 "3"(8), 5 "8"(13), 6 "="(15).
1. Embedding of "4" (row 9 of E), first six: [-0.314, 0.600, -0.532, -0.590, 0.390, 0.521]; sum of squares 7.992.
2. RMSNorm: rms = sqrt(7.992/32) = 0.4998; g1 first six [0.961, 0.989, 1.071, 0.806, 0.901, 1.047];
   n first six [-0.605, 1.187, -1.139, -0.951, 0.704, 1.091]. (n1, n2 answered: 1.187, -1.139.)
3. Layer 1 attention at "=" (pos 6), head 1, scores q.k/4 for keys 0..6:
   [2.055, 4.512, 7.200, 1.180, 5.006, 3.972, 3.154] -> softmax [0.005, 0.055, 0.803, 0.002, 0.090, 0.032, 0.014].
   Head 2 weights: [0.002, 0.341, 0.222, 0.064, 0.183, 0.086, 0.102].
   Head 1 puts 80% on "7": the next token to write is "7" (the working starts "7+8=15").
   Worked: rotated q(6).k(5) = 15.886, / sqrt(16) = 3.972.
**Open questions given to him:** (a) verify 0.803 by hand (e^7.2 ~ 1339.4); (b) why divide by sqrt(16);
(c) predict where head 1 looks just before writing the "8".

## Plan for the next sessions
1. Warm-up: the 0.803 softmax.
2. Backwards through layer 1: scores = q.k/4 -> RoPE (derive the rotation) -> Q/K/V from n -> RMSNorm.
3. Forwards: W_O + residual, second RMSNorm, SwiGLU (SiLU, gate x up), W_down + residual.
4. Layer 2 and the output: final norm, W_out scores, softmax, cross-entropy.
5. Backward pass: dlogits = (p - onehot)/N, then back through every step (explorer "Backward gradients").
Each session ~2 hours; stop at a clean point. Mornings are for this on 2026-12-08; normally Rust mornings, maths afternoons.

## Related context (only if he asks)
- His research track (why training is slow, data mixing, publishing plan) lives in a separate chat and in this repo's
  `docs/ARTICLES_PLAN.md`; the Rust curriculum lives in his Curriculum Gap Tracker and its own chat.
