"""
Experiment: does choosing data by its flavour forces speed up SFT?

Start: the pretrained snapshot. Task: SFT on worked reasoning (answer-only loss), same pool of 1000
problems, same AdamW / lr / batch / schedule as the main run. Only the choice of examples differs.

Flavours (4): carry in the ones column (yes/no) x answer has 3 digits (yes/no).

  random       : batches drawn uniformly from the pool (the main run's recipe)
  interaction  : every K steps, measure each flavour's force g_f on a small probe batch and
                 its predicted help to the whole task, s_f = g_f . G  (G = pool-weighted sum of
                 all flavour forces; first-order: a step on f lowers the total loss by eta*s_f).
                 Next K steps draw flavour f with probability ∝ max(s_f, 0) + floor.
The probe costs extra forward/backward passes; they are counted in 'examples processed'.
"""
import json, sys, time, numpy as np
import model as M, data as Dt
from tok import Tokenizer, PAD, EOS

train_pairs, eval_pairs = Dt.split_pairs()
pre_texts = Dt.pretrain_texts(train_pairs, 60000)
pool_pairs = train_pairs[200:1200]
tok = Tokenizer.train(pre_texts[:5000] + [Dt.prompt(a, b) + Dt.reasoning(a, b) for a, b in pool_pairs], n_merges=10)

def flavour(a, b):
    return 2 * int((a % 10 + b % 10) >= 10) + int(a + b >= 100)
FL = ["no carry, 2-digit", "no carry, 3-digit", "carry, 2-digit", "carry, 3-digit"]
by_f = {f: [p for p in pool_pairs if flavour(*p) == f] for f in range(4)}
pi = np.array([len(by_f[f]) for f in range(4)], float); pi /= pi.sum()

def encode(pairs):
    seqs, pls = [], []
    for a, b in pairs:
        pt = tok.encode(Dt.prompt(a, b), bos=True); seqs.append(pt + tok.encode(Dt.reasoning(a, b), eos=True)); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]; mask = (tgt != PAD).astype(float)
    for i, pl in enumerate(pls): mask[i, :pl - 1] = 0
    return inp, tgt, mask

def lossgrad(P, pairs):
    inp, tgt, mask = encode(pairs)
    logits, c = M.forward(P, inp); L, dl, _ = M.ce_loss(logits, tgt, mask); G, _ = M.backward(P, c, dl)
    return L, G

ev = eval_pairs[:200]
ev_prompts = np.array([tok.encode(Dt.prompt(a, b), bos=True) for a, b in ev])
def accuracy(P):
    out = M.generate(P, ev_prompts, max_new=26, eos=EOS, temperature=0.0)
    ok = 0
    for (a, b), row in zip(ev, out):
        row = list(row); text = tok.decode(row[: row.index(EOS)] if EOS in row else row)
        ok += Dt.parse_answer(text) == a + b
    return ok / len(ev)

def run(method, seed, steps=400, batch=64, lr=2e-3, warmup=50, K=25, probe=16, floor=0.05, every=25):
    rng = np.random.default_rng(seed)
    z = np.load("snap_1_pretrained.npz"); P = {k: z[k].astype(float).copy() for k in z}
    opt = M.AdamW(P, lr); w = pi.copy(); seen = 0; curve = []; mix = []
    for s in range(steps):
        if method == "interaction" and s % K == 0:
            g = []
            for f in range(4):
                idx = rng.integers(0, len(by_f[f]), probe)
                _, G = lossgrad(P, [by_f[f][i] for i in idx]); seen += probe
                g.append(np.concatenate([G[k].ravel() for k in G]))
            g = np.array(g); Gtot = (pi[:, None] * g).sum(0)
            score = g @ Gtot
            w = np.maximum(score, 0) / max(np.maximum(score, 0).sum(), 1e-12)
            w = (1 - floor * 4) * w + floor
            mix.append([round(x, 3) for x in w])
        if method == "random":
            idx = rng.integers(0, len(pool_pairs), batch); pairs = [pool_pairs[i] for i in idx]
        else:
            fs = rng.choice(4, batch, p=w); pairs = [by_f[f][rng.integers(0, len(by_f[f]))] for f in fs]
        _, G = lossgrad(P, pairs); seen += batch
        opt.step(P, G, M.lr_schedule(s, steps, warmup))
        if (s + 1) % every == 0:
            curve.append({"step": s + 1, "examples": seen, "acc": accuracy(P)})
    return {"curve": curve, "mix": mix}

if __name__ == "__main__":
    print("pool flavour shares", dict(zip(FL, [round(x, 3) for x in pi])))
    out = {"flavours": FL, "pool_share": pi.tolist(), "runs": {}}
    for method in ["random", "interaction"]:
        for seed in [0, 1, 2]:
            t0 = time.time(); r = run(method, seed)
            out["runs"][f"{method}_{seed}"] = r
            print(method, seed, f"{time.time()-t0:.0f}s", [(c["step"], c["acc"]) for c in r["curve"]], flush=True)
            json.dump(out, open("exp_flavour_schedule.json", "w"), indent=1)
