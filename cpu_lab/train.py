"""
Train the model through every stage and save snapshots + logs.

  stage 0  untrained          random weights
  stage 1  pretraining        next-token prediction on plain addition facts
  stage 2  SFT                worked reasoning examples, loss only on the answer part
  stage 3  RL (GRPO)          sample groups of reasoning traces, reward = correct final answer,
                              group-relative advantages, KL penalty to the SFT model
"""
import json, time, sys
import numpy as np
import model as M
import data as Dt
from tok import Tokenizer, PAD, BOS, EOS

rng = np.random.default_rng(0)
CFG = M.CFG
LOG = {"pretrain": [], "sft": [], "rl": [], "eval": []}

# ------------------------------------------------------------------ data + tokenizer
train_pairs, eval_pairs = Dt.split_pairs()
pre_texts = Dt.pretrain_texts(train_pairs, 60000)
N_SFT = int(sys.argv[4]) if len(sys.argv) > 4 else 400
sft_pairs = train_pairs[200:200 + N_SFT]
sft_texts = [(Dt.prompt(a, b), Dt.reasoning(a, b)) for a, b in sft_pairs]
tok = Tokenizer.train(pre_texts[:5000] + [p + c for p, c in sft_texts], n_merges=10)
V = len(tok.vocab)
print("vocab", V, tok.vocab)
print("merges", tok.merges)
ex_p, ex_c = Dt.prompt(47, 38), Dt.reasoning(47, 38)
print("example", ex_p + ex_c, [tok.vocab[i] for i in tok.encode(ex_p + ex_c, bos=True, eos=True)])


def pad_batch(seqs):
    T = max(len(s) for s in seqs)
    arr = np.full((len(seqs), T), PAD, dtype=int)
    for i, s in enumerate(seqs):
        arr[i, : len(s)] = s
    return arr


def make_lm_batch(seqs, prompt_lens=None):
    """inputs = seq[:-1], targets = seq[1:]; mask = 1 on real targets (after the prompt if given)."""
    arr = pad_batch(seqs)
    inp, tgt = arr[:, :-1], arr[:, 1:]
    mask = (tgt != PAD).astype(float)
    if prompt_lens is not None:
        for i, pl in enumerate(prompt_lens):
            mask[i, : pl - 1] = 0.0            # don't train on predicting the prompt
    return inp, tgt, mask


# ------------------------------------------------------------------ evaluation
def evaluate(P, pairs, mode, n=None):
    """mode 'direct': answer right after '='.  mode 'reason': full reasoning trace."""
    pairs = pairs[:n] if n else pairs
    prompts = np.array([tok.encode(Dt.prompt(a, b), bos=True) for a, b in pairs])
    out = M.generate(P, prompts, max_new=26, eos=EOS, temperature=0.0)
    correct, formed = 0, 0
    samples = []
    for (a, b), row in zip(pairs, out):
        row = list(row)
        text = tok.decode(row[: row.index(EOS)] if EOS in row else row)
        if mode == "direct":
            first = text.split(" ")[0]
            ans = int(first) if first.isdigit() else None
        else:
            ans = Dt.parse_answer(text)
        formed += ans is not None
        correct += ans == a + b
        if len(samples) < 5:
            samples.append(f"{a}+{b}= {text}")
    return correct / len(pairs), formed / len(pairs), samples


def run_supervised(P, texts_fn, steps, lr, warmup, batch, name, prompt_masked):
    opt = M.AdamW(P, lr)
    t0 = time.time()
    for s in range(steps):
        seqs, pls = texts_fn(batch)
        inp, tgt, mask = make_lm_batch(seqs, pls if prompt_masked else None)
        logits, cache = M.forward(P, inp)
        loss, dlog, _ = M.ce_loss(logits, tgt, mask)
        G, _ = M.backward(P, cache, dlog)
        gn = opt.step(P, G, M.lr_schedule(s, steps, warmup))
        if s % 25 == 0 or s == steps - 1:
            LOG[name].append({"step": s, "loss": round(loss, 4), "grad_norm": round(gn, 4)})
        if s % 250 == 0 or s == steps - 1:
            print(f"[{name}] step {s} loss {loss:.4f} |g| {gn:.3f}  {time.time() - t0:.0f}s", flush=True)
    return P


def snapshot(P, name):
    np.savez(f"snap_{name}.npz", **P)


# ------------------------------------------------------------------ stage 0
P = M.init_params(V, CFG, seed=0)
snapshot(P, "0_untrained")

# ------------------------------------------------------------------ stage 1: pretraining
def pre_batch(b):
    idx = rng.integers(0, len(pre_texts), b)
    return [tok.encode(pre_texts[i], bos=True, eos=True) for i in idx], None

PRE_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
P = run_supervised(P, pre_batch, PRE_STEPS, 3e-3, 100, 64, "pretrain", False)
snapshot(P, "1_pretrained")
acc_d, _, smp = evaluate(P, eval_pairs, "direct")
LOG["eval"].append({"stage": "pretrained", "direct_acc": acc_d, "samples": smp})
print("pretrained direct accuracy", acc_d, smp)

# ------------------------------------------------------------------ stage 2: SFT
def sft_batch(b):
    idx = rng.integers(0, len(sft_texts), b)
    seqs, pls = [], []
    for i in idx:
        p, c = sft_texts[i]
        pt = tok.encode(p, bos=True)
        seqs.append(pt + tok.encode(c, eos=True))
        pls.append(len(pt))
    return seqs, pls

SFT_STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 600
P = run_supervised(P, sft_batch, SFT_STEPS, 2e-3, 50, 64, "sft", True)
snapshot(P, "2_sft")
acc_r, form_r, smp = evaluate(P, eval_pairs, "reason")
LOG["eval"].append({"stage": "sft", "reason_acc": acc_r, "well_formed": form_r, "samples": smp})
print("SFT reasoning accuracy", acc_r, "well-formed", form_r, smp)

# ------------------------------------------------------------------ stage 3: RL with GRPO
RL_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
NP, GROUP, BETA = 16, 8, 0.02
RL_LR = float(sys.argv[5]) if len(sys.argv) > 5 else 2e-4
P_ref = {k: v.copy() for k, v in P.items()}              # frozen SFT model for the KL penalty
opt = M.AdamW(P, RL_LR, wd=0.0)
t0 = time.time()
for s in range(RL_STEPS):
    pidx = rng.integers(0, len(train_pairs), NP)
    pairs = [train_pairs[i] for i in pidx]
    prompts = np.array([tok.encode(Dt.prompt(a, b), bos=True) for a, b in pairs])
    prompts_rep = np.repeat(prompts, GROUP, axis=0)
    comp = M.generate(P, prompts_rep, max_new=26, eos=EOS, rng=rng, temperature=1.0)
    rewards, seqs = [], []
    for k, row in enumerate(comp):
        a, b = pairs[k // GROUP]
        row = list(row)
        body = row[: row.index(EOS) + 1] if EOS in row else row
        text = tok.decode([t for t in body if t != EOS])
        rewards.append(1.0 if Dt.parse_answer(text) == a + b else 0.0)
        seqs.append(list(prompts_rep[k]) + body)
    r = np.array(rewards).reshape(NP, GROUP)
    std = r.std(1, keepdims=True)
    adv = np.where(std > 0, (r - r.mean(1, keepdims=True)) / (std + 1e-6), 0.0).ravel()
    zero_signal = float(np.mean(std[:, 0] == 0))
    inp, tgt, mask = make_lm_batch(seqs, [prompts.shape[1]] * len(seqs))
    weights = mask * adv[:, None]                       # every completion token gets its answer's advantage
    logits, cache = M.forward(P, inp)
    ref_logits, _ = M.forward(P_ref, inp)
    pg, dpg, _ = M.ce_loss(logits, tgt, weights)
    pg = pg * np.sum(np.abs(weights) > 0) / max(mask.sum(), 1)
    dpg = dpg * np.sum(np.abs(weights) > 0) / max(mask.sum(), 1)   # normalise by all completion tokens
    kl, dkl = M.kl_to_ref(logits, ref_logits, mask)
    G, _ = M.backward(P, cache, dpg + BETA * dkl)
    gn = opt.step(P, G, min(1.0, (s + 1) / 10))
    LOG["rl"].append({"step": s, "reward": round(float(r.mean()), 4), "kl": round(kl, 5),
                      "zero_signal_groups": round(zero_signal, 3), "grad_norm": round(gn, 4)})
    if s % 20 == 0 or s == RL_STEPS - 1:
        print(f"[rl] step {s} reward {r.mean():.3f} kl {kl:.4f} zero-signal {zero_signal:.2f}  {time.time() - t0:.0f}s", flush=True)
    if s % 50 == 49:
        acc, _, _ = evaluate(P, eval_pairs, "reason", n=200)
        LOG["eval"].append({"stage": f"rl_step_{s + 1}", "reason_acc": acc})
        print("  eval reasoning accuracy", acc)
snapshot(P, "3_rl")
acc_r, form_r, smp = evaluate(P, eval_pairs, "reason")
LOG["eval"].append({"stage": "rl", "reason_acc": acc_r, "well_formed": form_r, "samples": smp})
print("RL reasoning accuracy", acc_r, "well-formed", form_r, smp)

json.dump({"log": LOG, "tokenizer": tok.to_dict(), "cfg": CFG, "V": V,
           "eval_pairs": eval_pairs[:50], "sft_pairs": sft_pairs[:50]}, open("train_log.json", "w"))
print("done")
