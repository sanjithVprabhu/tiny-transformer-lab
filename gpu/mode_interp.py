"""G25: what do a model's "noise modes" encode? Reading a model from how it is wrong.

G24 found that a trained parent's answers on nonsense vary along a few dozen directions (noise modes), and that a student
copying only those learns the skill. Here each mode is opened up and labelled:

Number model (answers 0..520): each mode is a shape over the 521 possible answers.
  output side  how much of the shape is explained by
                 size       a line / curve in n (big vs small answers)
                 parity     the period-2 clock (even vs odd)
                 mod 5, mod 10, mod 100   the period-5 / 10 / 100 clocks (last digit, last two digits)
               plus the shape's strongest periods (Fourier spectrum along n)
  input side   which property of the nonsense prompt turns the mode up or down: each token's value, its last digit,
               its parity, its size, where the + and = sit (R^2 of a linear fit on each property)
Text model (next byte): each mode is a shape over the 256 bytes: its strongest bytes on each side and how well byte
classes (space, vowels, consonants, capitals, digits, punctuation, newline) explain it; input side: the class of the
current byte.
A mode counts as READABLE if one label explains at least half of it (R^2 >= 0.5).

    python mode_interp.py --results results [--modes 16]   -> results/G25_MODE_INTERP.md + results/mode_interp.json
"""
import argparse, glob, json, math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def r2(X, y):
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    return float(1 - (e @ e) / max(((y - y.mean()) ** 2).sum(), 1e-12))

def eta2(groups, y):
    """Share of y's variance explained by which group each row is in (like R^2 with one dummy per group)."""
    g = np.unique(groups, return_inverse=True)[1]; m = np.bincount(g, weights=y) / np.maximum(np.bincount(g), 1)
    return float(((m[g] - y.mean()) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))

def modes_of(Z, k):
    Z = Z - Z.mean(-1, keepdim=True); mu = Z.mean(0); U, S, Vh = torch.linalg.svd(Z - mu, full_matrices=False)
    var = (S ** 2) / (S ** 2).sum(); coef = ((Z - mu) @ Vh[:k].T)
    return Vh[:k].numpy(), var[:k].numpy(), coef.numpy()

def periodic_score(v, periods=(2, 5, 10)):
    """Share of a mode's power (over answers 0..N-1) within one bin of the given periods."""
    F = np.abs(np.fft.rfft(v - v.mean())) ** 2; N = len(v); tot = F[1:].sum() or 1.0; s = 0.0
    for T in periods:
        k = int(round(N / T)); s += F[max(1, k - 1): min(len(F), k + 2)].sum()
    return float(s / tot)

def number_model(par, L, AD, nmodes, nprompt=8192):
    with torch.no_grad():
        X = AD.junk("junk", nprompt, torch.Generator().manual_seed(99))
        Z = torch.cat([par(X[i:i + 2048])[:, -1, :L.N] for i in range(0, nprompt, 2048)])
    V, var, C = modes_of(Z, nmodes); N = L.N; n = np.arange(N, dtype=np.float64)
    out_feats = {"size": np.column_stack([n / N, (n / N) ** 2])}
    for T in (2, 5, 10, 100): out_feats[f"mod {T}" if T > 2 else "parity"] = np.column_stack([np.cos(2 * np.pi * n / T), np.sin(2 * np.pi * n / T)])
    Xn = X.numpy(); isnum = Xn < N
    in_feats = {}
    for p in range(4):
        v = np.where(isnum[:, p], Xn[:, p], 0).astype(np.float64)
        in_feats[f"token {p + 1} size"] = np.column_stack([v / N, isnum[:, p]])
        in_feats[f"token {p + 1} last digit"] = np.column_stack([np.cos(2 * np.pi * v / 10), np.sin(2 * np.pi * v / 10), isnum[:, p]])
        in_feats[f"token {p + 1} parity"] = np.column_stack([(v % 2), isnum[:, p]])
        in_feats[f"token {p + 1} is + or ="] = np.column_stack([Xn[:, p] == L.PLUS, Xn[:, p] == L.EQ]).astype(float)
    in_feats["sum of number tokens, last digit"] = (lambda s: np.column_stack([np.cos(2 * np.pi * s / 10), np.sin(2 * np.pi * s / 10)]))(np.where(isnum, Xn, 0).sum(1).astype(float))
    rows = []
    for i in range(len(V)):
        v = V[i].astype(np.float64); o = {k: r2(f, v) for k, f in out_feats.items()}; best = max(o, key=o.get)
        F = np.abs(np.fft.rfft(v - v.mean())) ** 2; top = np.argsort(F[1:])[::-1][:3] + 1
        ii = {k: r2(f, C[:, i]) for k, f in in_feats.items()}
        for p in range(4): ii[f"which token is at position {p + 1}"] = eta2(Xn[:, p], C[:, i])
        bi = max(ii, key=ii.get)
        rows.append({"mode": i + 1, "variance": round(float(var[i]), 4), "best_output_label": best, "output_r2": round(o[best], 3),
                     "output_r2_all": {k: round(x, 3) for k, x in o.items()}, "top_periods": [float(round(N / k, 1)) for k in top],
                     "periodic_2_5_10": round(periodic_score(v), 3), "best_input_label": bi, "input_r2": round(ii[bi], 3)})
    return rows

def text_model(par, AT, tr, nmodes, ctx):
    J = AT.Junk(tr, 7)
    with torch.no_grad(): X = J.make("junk", 128, ctx); Z = par(X).reshape(-1, 256)
    V, var, C = modes_of(Z, nmodes); b = np.arange(256)
    ch = lambda f: np.array([f(chr(x)) for x in b], dtype=float)
    classes = {"space": ch(lambda c: c == " "), "vowel": ch(lambda c: c in "aeiouAEIOU"), "consonant": ch(lambda c: c.isalpha() and c.isascii() and c not in "aeiouAEIOU"),
               "capital": ch(lambda c: c.isupper() and c.isascii()), "digit": ch(lambda c: c.isdigit() and c.isascii()), "punctuation": ch(lambda c: c in ".,;:!?'\"()-"), "newline": ch(lambda c: c == "\n"),
               "non-ASCII byte": (b >= 128).astype(float)}
    xb = X.reshape(-1).numpy(); cur = {k: v[xb] for k, v in classes.items()}
    show = lambda i: repr(chr(i)) if 32 <= i < 127 else f"0x{i:02x}"
    rows = []
    for i in range(len(V)):
        v = V[i].astype(np.float64); o = {k: r2(f, v) for k, f in classes.items()}; best = max(o, key=o.get)
        ii = {k: r2(f, C[:, i]) for k, f in cur.items()}; ii["exact current byte"] = eta2(xb, C[:, i]); bi = max(ii, key=ii.get); order = np.argsort(v)
        rows.append({"mode": i + 1, "variance": round(float(var[i]), 4), "best_output_label": best, "output_r2": round(o[best], 3),
                     "pushes_up": "".join(show(int(j)) + " " for j in order[::-1][:8]).strip(), "pushes_down": "".join(show(int(j)) + " " for j in order[:8]).strip(),
                     "best_input_label": bi if bi.startswith("exact") else "current byte is " + bi, "input_r2": round(ii[bi], 3)})
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--data", default="data/prose"); ap.add_argument("--modes", type=int, default=16)
    ap.add_argument("--out", default=None); a = ap.parse_args(); out = a.out or a.results; R = {}; md = ["# G25: what the noise modes encode", "",
          "A mode is READABLE when one label explains at least half of it (R^2 >= 0.5). Output side: the mode's shape over the possible answers. Input side: what in the nonsense prompt turns the mode up or down.", ""]
    import llm_numbers as L, absurd_distill as AD
    for p in sorted(glob.glob(os.path.join(a.results, "parents_*", "g17_*"))):
        if not os.path.exists(os.path.join(p, "model.pt")): continue
        cfg = json.load(open(os.path.join(p, "config.json"))); m = L.build(cfg); m.load_state_dict(torch.load(os.path.join(p, "model.pt"), map_location="cpu")); m.eval()
        rows = number_model(m, L, AD, a.modes); name = os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p); R[name] = rows
        rd = sum(r["output_r2"] >= 0.5 for r in rows)
        md += [f"## Number model {name}: {rd} of {len(rows)} modes readable on the output side", "",
               "| Mode | Variance | Output: best label (R^2) | Strongest periods | Period 2/5/10 share | Input: best label (R^2) |", "| --- | --- | --- | --- | --- | --- |"]
        md += [f"| {r['mode']} | {r['variance']:.3f} | {r['best_output_label']} ({r['output_r2']}) | {r['top_periods']} | {r['periodic_2_5_10']} | {r['best_input_label']} ({r['input_r2']}) |" for r in rows] + [""]
    import absurd_text as AT
    for p in sorted(glob.glob(os.path.join(a.results, "g23_parent_*"))):
        if not os.path.exists(os.path.join(p, "model.pt")) or not os.path.exists(os.path.join(a.data, "train.bin")): continue
        sd = torch.load(os.path.join(p, "model.pt"), map_location="cpu"); d = sd["E.weight"].shape[1]; ctx = sd["P"].shape[0]
        Lr = int(p.split("_L")[1].split("_")[0]); seed = int(p.rsplit("_s", 1)[1]); m = AT.GPT(d, Lr, 4 if d <= 256 else 6, ctx, seed); m.load_state_dict(sd); m.eval()
        tr = torch.from_numpy(np.fromfile(os.path.join(a.data, "train.bin"), dtype=np.uint8).astype(np.int64))
        rows = text_model(m, AT, tr, a.modes, ctx); name = os.path.basename(p); R[name] = rows; rd = sum(r["output_r2"] >= 0.5 for r in rows)
        md += [f"## Text model {name}: {rd} of {len(rows)} modes readable on the output side", "",
               "| Mode | Variance | Output: best byte class (R^2) | Bytes pushed up | Bytes pushed down | Input (R^2) |", "| --- | --- | --- | --- | --- | --- |"]
        md += [f"| {r['mode']} | {r['variance']:.3f} | {r['best_output_label']} ({r['output_r2']}) | `{r['pushes_up']}` | `{r['pushes_down']}` | {r['best_input_label']} ({r['input_r2']}) |" for r in rows] + [""]
    if not R: md += ["No parents found yet: run G22 / G23 first (they train the parents)."]
    os.makedirs(out, exist_ok=True); json.dump(R, open(os.path.join(out, "mode_interp.json"), "w"), indent=1)
    open(os.path.join(out, "G25_MODE_INTERP.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))

if __name__ == "__main__":
    main()
