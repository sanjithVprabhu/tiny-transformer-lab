"""
Probe the loss landscape of the trained tiny transformer at each stage.
Loss L(theta) = answer-only cross-entropy on a fixed set of 256 worked SFT examples.

  1. net force   |grad L|  vs  average size of each example's own force
  2. symmetry    two different weight settings that give the same loss exactly
  3. stiffness   top Hessian eigenvalues (power iteration / Lanczos with Hessian-vector products)
                 and the curvature along the symmetry direction (should be ~0)
"""
import json, numpy as np
import model as M, data as Dt
from tok import Tokenizer, PAD

train_pairs, _ = Dt.split_pairs()
pre_texts = Dt.pretrain_texts(train_pairs, 60000)
sft_pairs = train_pairs[200:1200]
sft_texts = [(Dt.prompt(a, b), Dt.reasoning(a, b)) for a, b in sft_pairs]
tok = Tokenizer.train(pre_texts[:5000] + [p + c for p, c in sft_texts], n_merges=10)

def batch(pairs):
    seqs, pls = [], []
    for p, c in pairs:
        pt = tok.encode(p, bos=True); seqs.append(pt + tok.encode(c, eos=True)); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]
    mask = (tgt != PAD).astype(float)
    for i, pl in enumerate(pls): mask[i, :pl - 1] = 0
    return inp, tgt, mask

inp, tgt, mask = batch(sft_texts[:256])
names = None

def flat(G): return np.concatenate([G[k].ravel() for k in names])
def unflat(v, P):
    out, i = {}, 0
    for k in names:
        n = P[k].size; out[k] = v[i:i + n].reshape(P[k].shape); i += n
    return out

def loss_grad(P, I=inp, Tg=tgt, Mk=mask):
    logits, c = M.forward(P, I)
    L, dl, _ = M.ce_loss(logits, Tg, Mk)
    G, _ = M.backward(P, c, dl)
    return L, flat(G)

def hvp(P, v, eps=1e-4):
    th = flat(P)
    _, gp = loss_grad(unflat(th + eps * v, P)); _, gm = loss_grad(unflat(th - eps * v, P))
    return (gp - gm) / (2 * eps)

def lanczos(P, k=30, seed=0):
    n = flat(P).size; rng = np.random.default_rng(seed)
    q = rng.standard_normal(n); q /= np.linalg.norm(q)
    Q, a, b = [q], [], []
    qprev, beta = np.zeros(n), 0.0
    for j in range(k):
        w = hvp(P, Q[-1]) - beta * qprev
        al = w @ Q[-1]; w -= al * Q[-1]
        for qq in Q: w -= (w @ qq) * qq           # full re-orthogonalisation
        beta = np.linalg.norm(w); a.append(al); b.append(beta)
        qprev = Q[-1]; Q.append(w / beta)
    Tm = np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1)
    return np.sort(np.linalg.eigvalsh(Tm))[::-1]

out = {}
for stage in ["0_untrained", "1_pretrained", "2_sft", "3_rl"]:
    z = np.load(f"snap_{stage}.npz"); P = {k: z[k].astype(float) for k in z}
    names = list(P.keys())
    L, g = loss_grad(P)
    # per-example forces: each example's own gradient
    per = []
    for i in range(0, 64):
        _, gi = loss_grad(P, inp[i:i+1], tgt[i:i+1], mask[i:i+1]); per.append(gi)
    per = np.array(per)
    net64 = np.linalg.norm(per.mean(0)); each = np.linalg.norm(per, axis=1).mean()
    # symmetry 1: shuffle the 64 SwiGLU hidden neurons of layer 0
    perm = np.random.default_rng(1).permutation(64)
    P2 = dict(P); P2["0.Wg"] = P["0.Wg"][perm]; P2["0.Wu"] = P["0.Wu"][perm]; P2["0.Wd"] = P["0.Wd"][:, perm]
    L2, _ = loss_grad(P2)
    dist = np.linalg.norm(flat(P2) - flat(P))
    # symmetry 2: Wq -> c Wq, Wk -> Wk / c (scores q.k unchanged). Tangent direction: (+Wq, -Wk)
    P3 = dict(P); P3["0.Wq"] = 1.7 * P["0.Wq"]; P3["0.Wk"] = P["0.Wk"] / 1.7
    L3, _ = loss_grad(P3)
    vs = {k: np.zeros_like(P[k]) for k in names}; vs["0.Wq"] = P["0.Wq"].copy(); vs["0.Wk"] = -P["0.Wk"]
    vs = flat(vs); vs /= np.linalg.norm(vs)
    curv_sym = vs @ hvp(P, vs)
    eig = lanczos(P, k=40)
    out[stage] = dict(loss=L, grad_norm=float(np.linalg.norm(g)), net_force_64=float(net64), mean_each_force_64=float(each),
                      grad_along_sym=float(g @ vs),
                      perm_loss=L2, perm_dist=float(dist), qk_scaled_loss=L3, curv_along_symmetry=float(curv_sym),
                      top_eigs=[float(x) for x in eig[:8]], lanczos_ritz_smallest=[float(x) for x in eig[-4:]],
                      cond_top_over_10th=float(eig[0] / eig[9]))
    print(stage, json.dumps(out[stage], indent=1))
json.dump(out, open("landscape_probe.json", "w"), indent=1)
