"""H2 'one-block extrapolation': lock the earlier block, push the loss forward instead of backpropagating through everything.
 Arms (SFT from the pretrained model; steps to 90%, cap 800; 4 seeds):
  backprop     : normal training, gradients flow through both blocks.
  local        : each block learns from its OWN loss. Block 1 gets a 1-layer model's loss (block 1 -> its own head);
                 block 2 + head get the full model's loss, but nothing flows back into block 1 (no end-to-end backprop).
  greedy       : first train block 1 alone with its own head (400 steps), then freeze it and train block 2 + head (400 steps).
"""
import json, sys, numpy as np
from multiprocessing import Pool
import lab, model as M, data as Dt
from exp_flavour_schedule import tok, ev
from tok import EOS
CFG1 = dict(M.CFG, n_layers=1)
EVP = np.array([tok.encode(Dt.prompt(a, b), bos=True) for a, b in ev])
def acc(P, cfg=M.CFG):
    out = M.generate(P, EVP, max_new=26, eos=EOS, temperature=0.0, cfg=cfg); ok = 0
    for (a, b), row in zip(ev, out):
        row = list(row); ok += Dt.parse_answer(tok.decode(row[: row.index(EOS)] if EOS in row else row)) == a + b
    return ok / len(ev)
B1 = lambda k: k.startswith("0.")
def grads(P, b, cfg):
    logits, c = M.forward(P, b[0], cfg); L, dl, _ = M.ce_loss(logits, b[1], b[2]); G, _ = M.backward(P, c, dl, cfg); return L, G

def run(arm, seed, steps=800):
    rng = np.random.default_rng(seed); P = lab.load("1_pretrained"); o = M.AdamW(P, 2e-3)
    H = {"gf": P["gf"].copy(), "Wout": P["Wout"].copy()}; oh = M.AdamW(H, 2e-3)        # block 1's own head
    for s in range(steps):
        b = lab.encode([lab.pool_pairs[i] for i in rng.integers(0, 1000, 64)])
        if arm == "backprop":
            _, G = grads(P, b, M.CFG)
        elif arm == "local" or (arm == "greedy" and s < steps // 2):
            P1 = {k: v for k, v in P.items() if B1(k) or k == "E"}; P1.update(H)
            _, G1 = grads(P1, b, CFG1)
            if arm == "local":
                _, G = grads(P, b, M.CFG)
                for k in P:
                    if B1(k) or k == "E": G[k] = G1[k]
            else:
                G = {k: (G1[k] if (B1(k) or k == "E") else np.zeros_like(P[k])) for k in P}
            oh.step(H, {k: G1[k] for k in H}, M.lr_schedule(s, steps, 50))
        else:                                                    # greedy, second half: block 1 + E frozen
            _, G = grads(P, b, M.CFG)
            for k in P:
                if B1(k) or k == "E": G[k] = np.zeros_like(P[k])
        frozen = {k: P[k].copy() for k in P if arm == "greedy" and s >= steps // 2 and (B1(k) or k == "E")}
        o.step(P, G, M.lr_schedule(s, steps, 50))
        for k, v in frozen.items(): P[k][...] = v
        if arm == "greedy" and s == steps // 2 - 1:
            P1 = {k: v for k, v in P.items() if B1(k) or k == "E"}; P1.update(H); a1 = acc(P1, CFG1)
        if (s + 1) % 50 == 0:
            a = acc(P)
            if a >= 0.9: return (arm, seed), {"hit": s + 1, "final": a}
    return (arm, seed), {"hit": None, "final": a, **({"block-1-alone acc after stage 1": a1} if arm == "greedy" else {})}

if __name__ == "__main__":
    with Pool(2) as p: res = p.starmap(run, [(a, s) for a in ("backprop", "local", "greedy") for s in (200, 201, 202, 203)])
    out = {}
    for (a, s), r in res: out.setdefault(a, []).append(r)
    for a, r in out.items(): print(a, r, flush=True)
    json.dump(out, open("exp_h_layer.json", "w"))
