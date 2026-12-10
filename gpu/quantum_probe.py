"""G15: read a trained a + b mod p network as a wave system.

Hypothesis: turning token a into token a + b is "frequency tuning": inside the model, a shift by b is a rotation of each
frequency (a unitary operator), and the answer is read out by interference. Measured on trained networks
(real x^2 net = physics_wave R; complex z^2 net = cheap_math C), against the same networks untrained:

  shift_r2      how well one linear map M_b turns every embedding a into embedding a + b (in the embeddings' main subspace)
  unitarity     || M_b^T M_b - I || (0 = the shift preserves lengths and angles exactly, like quantum time evolution)
  eig_radius    mean | |lambda| - 1 | over M_b's eigenvalues (0 = all on the unit circle)
  angle_match   share of M_b's eigen-angles within half a step (pi/p) of 2 pi k b / p for one of the frequencies k the embedding uses
  group_law     || M_b - M_1^b || / || M_b ||: shifting by b = shifting by 1, b times (0 = exact)
  interference  share of the logit variance explained by (a + b - c) mod p alone: the output is a wave pattern in the
                phase difference, peaking where it is 0 (the right answer) and cancelling elsewhere
  out_top5      share of that pattern's power in its 5 strongest frequencies, and whether they are the embedding's own
Mode competition (from G12 snapshots, results/g12_*/emb.npz): per-frequency power over training, the step at which the
final 5 winning frequencies are already the top 5, against the click.
Usage: python quantum_probe.py [--g12 results] [--out results]
"""
import argparse, glob, json, os
import numpy as np, torch, torch.nn as nn

def train(net, p, seed, pen=0.0, steps=20000, extra=1000, dev="cpu"):
    g = torch.Generator().manual_seed(seed); A, B = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij"); A, B = A.ravel(), B.ravel()
    Y = (A + B) % p; idx = torch.randperm(p * p, generator=g); n = int(0.4 * p * p); tr, te = idx[:n], idx[n:]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98)); hit = None
    for s in range(steps):
        lo = net(A[tr], B[tr]); loss = nn.functional.cross_entropy(lo, Y[tr]) + pen * (lo ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if (s + 1) % 100 == 0:
            with torch.no_grad(): acc = (net(A[te], B[te]).argmax(-1) == Y[te]).float().mean().item()
            if acc >= 0.99: hit = hit or s + 1
            if hit and s + 1 >= hit + extra: break
    return hit

def realify(E): E = E.detach().cpu(); return torch.cat([E.real, E.imag], 1).numpy() if E.is_complex() else E.numpy()

def freqs_of(E, top=5):
    P = (np.abs(np.fft.rfft(E - E.mean(0), axis=0)) ** 2).sum(1); P[0] = 0; return np.argsort(P)[::-1][:top], P

def shift_probe(E, p):
    E = E.astype(np.float64); C = E - E.mean(0); U, S, Vt = np.linalg.svd(C, full_matrices=False)
    r = int(np.searchsorted(np.cumsum(S ** 2) / (S ** 2).sum(), 0.99) + 1); Z = C @ Vt[:r].T; ks, _ = freqs_of(E)
    M1 = np.linalg.lstsq(Z, np.roll(Z, -1, axis=0), rcond=None)[0]; rows = []
    for b in (1, 2, 3, 7, 13):
        Zb = np.roll(Z, -b, axis=0); M = np.linalg.lstsq(Z, Zb, rcond=None)[0]
        r2 = 1 - ((Z @ M - Zb) ** 2).sum() / ((Zb - Zb.mean(0)) ** 2).sum(); lam = np.linalg.eigvals(M)
        pred = np.concatenate([2 * np.pi * ks * b / p, -2 * np.pi * ks * b / p]); ang = np.angle(lam)
        dist = np.abs((ang[:, None] - pred[None] + np.pi) % (2 * np.pi) - np.pi).min(1)
        rows.append({"b": b, "shift_r2": r2, "unitarity": np.linalg.norm(M.T @ M - np.eye(r)) / np.sqrt(r), "eig_radius": np.abs(np.abs(lam) - 1).mean(),
                     "angle_match": (dist < np.pi / p).mean(), "group_law": np.linalg.norm(M - np.linalg.matrix_power(M1, b)) / np.linalg.norm(M)})
    return {"dims": r, "freqs": ks.tolist(), **{k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "b"}}

@torch.no_grad()
def interference(net, p, ks):
    A, B = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij"); L = net(A.ravel(), B.ravel()).float().numpy()   # (p*p, p)
    s = ((A.ravel() + B.ravel()) % p).numpy(); d = (s[:, None] - np.arange(p)[None]) % p; L = L - L.mean(1, keepdims=True)
    means = np.bincount(d.ravel(), weights=L.ravel()) / np.bincount(d.ravel()); expl = 1 - ((L - means[d]) ** 2).sum() / (L ** 2).sum()
    P = np.abs(np.fft.rfft(means)) ** 2; P[0] = 0; top = np.argsort(P)[::-1][:5]
    return {"interference": float(expl), "out_top5": float(P[top].sum() / P.sum()), "out_freqs": top.tolist(), "shared_with_embedding": len(set(top.tolist()) & set(ks)),
            "peak_at_answer": bool(np.argmax(means) == 0)}

def mode_competition(g12):
    out = {}
    for f in sorted(glob.glob(os.path.join(g12, "g12_*_pen0.0_p59_s*/emb.npz"))):
        z = np.load(f); name = os.path.basename(os.path.dirname(f)); click = next((int(s) for s, a in zip(z["steps"], z["acc"]) if a >= 0.9), None)
        final, _ = freqs_of(z["E"][-1]); fs = set(final.tolist()); lock = None; ent = []
        for E, st in zip(z["E"], z["steps"]):
            top, P = freqs_of(E); q = P[1:] / P[1:].sum(); ent.append(float(-(q * np.log(q + 1e-30)).sum() / np.log(len(q))))
            if lock is None and len(set(top.tolist()) & fs) >= 4: lock = int(st)
        out[name] = {"click": click, "winners_locked_in": lock, "freq_entropy_start": ent[0], "freq_entropy_end": ent[-1]}
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--g12", default="results"); ap.add_argument("--out", default="results"); ap.add_argument("--p", type=int, default=59)
    ap.add_argument("--seeds", type=int, default=3); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from physics_wave import Net as RNet
    from cheap_math import Net as CNet
    res = {"trained": [], "untrained": []}
    for kind in ("R", "C"):
        for s in range(a.seeds):
            mk = (lambda: RNet("R", a.p, s)) if kind == "R" else (lambda: CNet("C", a.p, s))
            for state in ("untrained", "trained"):
                net = mk(); hit = train(net, a.p, s) if state == "trained" else None
                E = realify(net.emb() if kind == "R" else net.E); sp = shift_probe(E, a.p); it = interference(net, a.p, sp["freqs"])
                row = {"net": kind, "seed": s, "hit": hit, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in {**sp, **it}.items()}}
                res[state].append(row); print(state, row, flush=True)
    res["mode_competition"] = mode_competition(a.g12)
    json.dump(res, open(os.path.join(a.out, "quantum_probe.json"), "w"), indent=1)
    for k, v in res["mode_competition"].items(): print(k, v)

if __name__ == "__main__":
    main()
