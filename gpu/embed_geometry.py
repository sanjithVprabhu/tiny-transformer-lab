"""G14: the geometry of embeddings: do they lie on a surface, and are they waves along the token order?

For an embedding table E (n tokens x d dims) with a natural token order (numbers 0..p-1, digits 0..9, bytes):
  norm_cv     spread of distances from the centre (std / mean of |E_i - mean|): 0 = every token on one sphere
  pr          participation ratio of the principal components: how many dimensions the cloud really uses
  ring_r2     share of the pairwise-distance pattern explained by (i - j) mod n alone: 1 = tokens sit on a ring / torus
              ordered like the numbers (distance depends only on how far apart they are around the circle)
  line_r2     the same for |i - j|: tokens laid out along a line in their natural order
  top5        share of power (along the token axis) in the 5 strongest frequencies: 1 = a superposition of 5 waves
Each of ring_r2, line_r2 and top5 is compared with the same table under 200 random token orders (the null):
z = (value - null mean) / null sd; "wave-like" only counts if z is large.
Usage:
  python embed_geometry.py results            # every g12/g13/g10 run with saved embeddings -> results/GEOMETRY.md
"""
import glob, json, os, sys
import numpy as np

def lag_r2(D, lag):
    off = ~np.eye(len(D), dtype=bool); y = D[off]; L = lag[off]
    means = np.bincount(L, weights=y) / np.maximum(np.bincount(L), 1)
    return 1 - ((y - means[L]) ** 2).sum() / ((y - y.mean()) ** 2).sum()

def measures(E, rng, nperm=200):
    E = np.asarray(E, dtype=np.float64); n = len(E); C = E - E.mean(0)
    r = np.linalg.norm(C, axis=1); ev = np.linalg.eigvalsh(C.T @ C / n)[::-1]; ev = ev[ev > 0]
    D = np.linalg.norm(E[:, None] - E[None], axis=-1); i = np.arange(n)
    ring = (i[None] - i[:, None]) % n; ring = np.minimum(ring, n - ring); line = np.abs(i[None] - i[:, None])
    def top5(X):
        P = (np.abs(np.fft.rfft(X - X.mean(0), axis=0)) ** 2).sum(1)[1:]; return np.sort(P)[::-1][:5].sum() / P.sum()
    out = {"norm_cv": r.std() / r.mean(), "pr": ev.sum() ** 2 / (ev ** 2).sum(), "ring_r2": lag_r2(D, ring), "line_r2": lag_r2(D, line), "top5": top5(E)}
    null = {k: [] for k in ("ring_r2", "line_r2", "top5")}
    for _ in range(nperm):
        pi = rng.permutation(n); Dp = D[np.ix_(pi, pi)]
        null["ring_r2"].append(lag_r2(Dp, ring)); null["line_r2"].append(lag_r2(Dp, line)); null["top5"].append(top5(E[pi]))
    for k, v in null.items(): v = np.array(v); out[k + "_null"] = v.mean(); out[k + "_z"] = (out[k] - v.mean()) / (v.std() + 1e-12)
    return {k: round(float(v), 3) for k, v in out.items()}

def trajectory(E_t, steps, acc, rng, every=1):
    """Measures over training; returns rows plus the step of the click (first acc >= 0.9)."""
    rows = []
    for t in range(0, len(E_t), every): m = measures(E_t[t], rng, nperm=40); rows.append({"step": int(steps[t]), "acc": float(acc[t]), **m})
    click = next((int(s) for s, a in zip(steps, acc) if a >= 0.9), None); return rows, click

def main():
    R = sys.argv[1] if len(sys.argv) > 1 else "results"; rng = np.random.default_rng(0); out = ["# Embedding geometry", ""]; allrows = {}
    for kind, pat in (("g12", "g12_*/emb.npz"), ("g13", "g13_*/emb.npz")):
        runs = sorted(glob.glob(os.path.join(R, pat)))
        if not runs: continue
        out += [f"## {kind}: final embeddings (z = distance above shuffled-order null, in standard deviations)", "",
                "| Run | Click step | norm_cv | PR | ring_r2 (z) | line_r2 (z) | top5 (z) |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for f in runs:
            z = np.load(f); E = z["E"][-1]; m = measures(E, rng); name = os.path.basename(os.path.dirname(f))
            click = next((int(s) for s, a in zip(z["steps"], z["acc"]) if a >= 0.9), None)
            out.append(f"| {name} | {click} | {m['norm_cv']} | {m['pr']} | {m['ring_r2']} ({m['ring_r2_z']}) | {m['line_r2']} ({m['line_r2_z']}) | {m['top5']} ({m['top5_z']}) |")
            rows, _ = trajectory(z["E"], z["steps"], z["acc"], rng, every=max(1, len(z["E"]) // 25)); allrows[name] = {"click": click, "rows": rows}
        out.append("")
    for f in sorted(glob.glob(os.path.join(R, "g10_*/tok_emb.npy"))):
        E = np.load(f); name = os.path.basename(os.path.dirname(f)); out += [f"## {name}: byte embeddings of a text model", ""]
        for label, ids in (("printable bytes 32-126", np.arange(32, 127)), ("letters a-z", np.arange(97, 123)), ("digits 0-9", np.arange(48, 58))):
            m = measures(E[ids], rng); out.append(f"- {label}: norm_cv {m['norm_cv']}, PR {m['pr']}, ring_r2 {m['ring_r2']} (z {m['ring_r2_z']}), line_r2 {m['line_r2']} (z {m['line_r2_z']}), top5 {m['top5']} (z {m['top5_z']})")
        cnt = None
        for dpath in ("data/prose/train.bin", os.path.join(R, "..", "data", "prose", "train.bin")):
            if os.path.exists(dpath): cnt = np.zeros(256); [np.add.at(cnt, np.fromfile(os.path.join(os.path.dirname(dpath), "..", d, "train.bin"), dtype=np.uint8)[:2_000_000], 1) for d in ("prose", "code", "maths")]; break
        if cnt is not None:
            seen = np.where(cnt > 100)[0]; nr = np.linalg.norm(E[seen] - E[seen].mean(0), axis=1)
            rho = np.corrcoef(np.argsort(np.argsort(np.log(cnt[seen]))), np.argsort(np.argsort(nr)))[0, 1]
            out.append(f"- distance from centre vs how often the byte occurs (rank correlation over {len(seen)} bytes): {rho:.2f}")
        out.append("")
    open(os.path.join(R, "GEOMETRY.md"), "w").write("\n".join(out)); json.dump(allrows, open(os.path.join(R, "geometry_trajectories.json"), "w"))
    print("\n".join(out))

if __name__ == "__main__":
    main()
