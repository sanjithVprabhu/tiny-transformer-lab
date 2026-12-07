"""
Test three hypotheses on the trained snapshots.
 H1 flavours: once a flavour of data is learned, its force (gradient) fades; different flavours push in different directions.
 H2 vicinity: later training stays near the earlier model (small distance, no loss barrier on the straight line).
 H3 extra conditions: which solution you land on is fixed by quantities set at the start (e.g. |Wq|^2 - |Wk|^2).
"""
import json, numpy as np
import model as M, data as Dt
from tok import Tokenizer, PAD

train_pairs, eval_pairs = Dt.split_pairs()
pre_texts = Dt.pretrain_texts(train_pairs, 60000)
sft_texts = [(Dt.prompt(a, b), Dt.reasoning(a, b)) for a, b in train_pairs[200:1200]]
tok = Tokenizer.train(pre_texts[:5000] + [p + c for p, c in sft_texts], n_merges=10)

def batch(pairs, prompt_masked=True):
    seqs, pls = [], []
    for p, c in pairs:
        pt = tok.encode(p, bos=True); seqs.append(pt + tok.encode(c, eos=True)); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]
    mask = (tgt != PAD).astype(float)
    if prompt_masked:
        for i, pl in enumerate(pls): mask[i, :pl - 1] = 0
    return inp, tgt, mask

carry = lambda a, b: (a % 10 + b % 10) >= 10
pool = eval_pairs                      # unseen problems
flav = {
    "no-carry sums": [(a, b) for a, b in pool if not carry(a, b)],
    "carry sums":    [(a, b) for a, b in pool if carry(a, b)],
}
B = {}
for name, prs in flav.items():
    txt = [(Dt.prompt(a, b), Dt.reasoning(a, b)) for a, b in prs]
    B[name + " A"] = batch(txt[0:60]); B[name + " B"] = batch(txt[60:120])
pt = [("", t) for t in pre_texts[50000:50120]]
B["plain facts A"] = batch(pt[:60], False); B["plain facts B"] = batch(pt[60:120], False)

def load(s):
    z = np.load(f"snap_{s}.npz"); return {k: z[k].astype(float) for k in z}
names = list(load("3_rl").keys())
flat = lambda G: np.concatenate([G[k].ravel() for k in names])

def lg(P, b):
    logits, c = M.forward(P, b[0]); L, dl, _ = M.ce_loss(logits, b[1], b[2]); G, _ = M.backward(P, c, dl)
    return L, flat(G)

stages = ["0_untrained", "1_pretrained", "2_sft", "3_rl"]
res = {"H1": {}, "H2": {}, "H3": {}}
for s in stages:
    P = load(s); g = {}; row = {}
    for k, b in B.items():
        L, gr = lg(P, b); g[k] = gr
        if k.endswith(" A"): row[k[:-2]] = {"loss": round(L, 4), "force": round(float(np.linalg.norm(gr)), 4)}
    cos = lambda x, y: round(float(g[x] @ g[y] / np.linalg.norm(g[x]) / np.linalg.norm(g[y])), 3)
    row["cos same flavour (carry A vs carry B)"] = cos("carry sums A", "carry sums B")
    row["cos same flavour (no-carry A vs B)"] = cos("no-carry sums A", "no-carry sums B")
    row["cos carry vs no-carry"] = cos("carry sums A", "no-carry sums A")
    row["cos sums vs plain facts"] = cos("carry sums A", "plain facts A")
    res["H1"][s] = row
    res["H3"][s] = {f"layer{l}": {"|Wq|^2": round(float((P[f'{l}.Wq']**2).sum()), 2), "|Wk|^2": round(float((P[f'{l}.Wk']**2).sum()), 2),
                                  "diff": round(float((P[f'{l}.Wq']**2).sum() - (P[f'{l}.Wk']**2).sum()), 3)} for l in (0, 1)}

# H2: distances and the straight-line path between consecutive stages
th = {s: flat(load(s)) for s in stages}
evalb = batch([(Dt.prompt(a, b), Dt.reasoning(a, b)) for a, b in pool[:200]])
def path(s1, s2):
    P = load(s1); out = []
    for t in np.linspace(0, 1, 11):
        v = (1 - t) * th[s1] + t * th[s2]; Q, i = {}, 0
        for k in names: n = P[k].size; Q[k] = v[i:i + n].reshape(P[k].shape); i += n
        out.append(round(lg(Q, evalb)[0], 4))
    return out
for s1, s2 in [("0_untrained", "1_pretrained"), ("1_pretrained", "2_sft"), ("2_sft", "3_rl")]:
    res["H2"][f"{s1} -> {s2}"] = {"distance": round(float(np.linalg.norm(th[s2] - th[s1])), 2),
                                   "relative to |weights|": round(float(np.linalg.norm(th[s2] - th[s1]) / np.linalg.norm(th[s1])), 3),
                                   "reasoning loss along straight line (t=0..1)": path(s1, s2)}
json.dump(res, open("flavour_probe.json", "w"), indent=1)
print(json.dumps(res, indent=1))
