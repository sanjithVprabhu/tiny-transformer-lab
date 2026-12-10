"""G23: the "absurdity anomaly" hypothesis at SENTENCE level -- a real text language model (a small GPT on English).

G22 tested it on number tokens. Here the parent is a byte-level causal transformer trained on English prose
(data/prose from prepare_data.py: wikitext-103 when downloaded, Python's documentation offline). A fresh student
never reads real text in the junk arms: it only copies the parent's next-byte distribution, at every position, on

  bytes    random bytes (not even letters)
  letters  random letters, spaces and punctuation in English frequencies (pronounceable-ish nonsense)
  salad    real words from the corpus in random order: grammatical nonsense sentences ("the of returns class a if")
  shuffle  real text with the letters scrambled inside each word, first letter kept ("teh fo rtuenrs")
  conlang  a MADE-UP LANGUAGE the parent never saw: 400 invented words (from invented syllables) in fixed word classes,
           sentences built by an invented grammar, with capitals and full stops ("Vosk tamu relin pa droke. ...")
  junk     a mix of bytes, letters, salad, shuffle
Controls / references
  labels   ordinary next-byte training on real text, no parent
  real     ordinary distillation on real text (parent's distribution at every position)
  junk+labels  half the batch junk distillation, half real-text training
Student and parent share their starting weights ("same") or not ("diff"); --T softens the parent (temperature).
Measured: the student's bits per byte on held-out REAL text every 100 steps (lower is better).
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

class GPT(nn.Module):
    def __init__(s, d, L, H, ctx, seed):
        super().__init__(); torch.manual_seed(seed)
        s.E = nn.Embedding(256, d); s.P = nn.Parameter(torch.randn(ctx, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        s.blocks = nn.TransformerEncoder(layer, L, enable_nested_tensor=False); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, 256)
        s.register_buffer("mask", torch.triu(torch.full((ctx, ctx), float("-inf")), 1))
    def forward(s, x):
        T = x.shape[1]; h = s.E(x) + s.P[:T]; return s.head(s.ln(s.blocks(h, mask=s.mask[:T, :T], is_causal=True)))

def batch(src, n, ctx, g):
    i = torch.randint(0, len(src) - ctx - 1, (n,), generator=g); idx = i[:, None] + torch.arange(ctx + 1)
    w = src[idx]; return w[:, :-1], w[:, 1:]

@torch.no_grad()
def bpb(m, val, ctx, n=64):
    g = torch.Generator().manual_seed(0); x, y = batch(val, n, ctx, g); dv = next(m.parameters()).device; x, y = x.to(dv), y.to(dv); m.eval()
    r = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1)).item() / math.log(2); m.train(); return round(r, 4)

class Junk:
    def __init__(s, train, seed):
        s.g = torch.Generator().manual_seed(seed); txt = bytes(train.numpy().astype(np.uint8)).decode("utf-8", "ignore")
        s.words = [w for w in txt.split() if w.isascii()][:200000]
        freq = np.bincount(train.numpy(), minlength=256).astype(np.float64); keep = np.zeros(256); keep[[ord(c) for c in "abcdefghijklmnopqrstuvwxyz .,"]] = 1
        s.letters = torch.tensor(freq * keep / (freq * keep).sum())
        s.train = train
    def make(s, kind, n, ctx):
        """Draw n junk sequences; salad/shuffle come from a pool of 8192 built once (building them is slow in Python)."""
        if kind in ("salad", "shuffle", "conlang"):
            if not hasattr(s, "pool"): s.pool = {}
            if kind not in s.pool: s.pool[kind] = s.build(kind, 8192, ctx)
            return s.pool[kind][torch.randint(0, 8192, (n,), generator=s.g)]
        return s.build(kind, n, ctx)
    def build(s, kind, n, ctx):
        if kind == "conlang":
            r = np.random.default_rng(12345); C, V = list("bdfgklmnprstvz"), list("aeiou")
            word = lambda: "".join(r.choice(C) + r.choice(V) + (r.choice(C) if r.random() < 0.4 else "") for _ in range(r.integers(1, 4)))
            cls = {k: [word() for _ in range(m)] for k, m in (("D", 6), ("N", 160), ("V", 120), ("A", 80), ("P", 10), ("C", 4))}
            rules = [["D", "N", "V", "D", "N"], ["D", "A", "N", "V"], ["N", "V", "P", "D", "N"], ["D", "N", "V", "C", "D", "N", "V"], ["P", "D", "A", "N", "N", "V"]]
            rr = np.random.default_rng(int(torch.randint(0, 2**31, (1,), generator=s.g))); out = []
            for _ in range(n):
                t = ""
                while len(t) < ctx:
                    sen = " ".join(cls[c][rr.integers(len(cls[c]))] for c in rules[rr.integers(len(rules))]); t += sen[0].upper() + sen[1:] + ". "
                out.append(list(t.encode())[:ctx])
            return torch.tensor(out)
        if kind == "bytes": return torch.randint(0, 256, (n, ctx), generator=s.g)
        if kind == "letters": return torch.multinomial(s.letters, n * ctx, replacement=True, generator=s.g).view(n, ctx)
        if kind in ("salad", "shuffle"):
            out = []
            rng = np.random.default_rng(int(torch.randint(0, 2**31, (1,), generator=s.g)))
            for _ in range(n):
                if kind == "salad": ws = [s.words[j] for j in torch.randint(0, len(s.words), (ctx // 3,), generator=s.g).tolist()]
                else:   # real text, letters scrambled inside each word (first letter kept)
                    k = int(torch.randint(0, len(s.train) - 4 * ctx, (1,), generator=s.g))
                    ws = [w[0] + "".join(rng.permutation(list(w[1:]))) if len(w) > 2 else w for w in bytes(s.train[k: k + 4 * ctx].numpy().astype(np.uint8)).decode("utf-8", "ignore").split()]
                b = list(" ".join(ws).encode("ascii", "ignore"))[:ctx]; out.append(b + [32] * (ctx - len(b)))
            return torch.tensor(out)
        ks = ["bytes", "letters", "salad", "shuffle"]; parts = [s.make(k, n // 4 + 1, ctx) for k in ks]
        return torch.cat(parts)[torch.randperm(4 * (n // 4 + 1), generator=s.g)[:n]]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--init", default="same", choices=["same", "diff"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=64); ap.add_argument("--parent_steps", type=int, default=3000); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--pcs", type=int, default=0, help="G24: copy only the top-K principal noise modes of the parent's answers");
    ap.add_argument("--data", default="data/prose"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = os.path.join(a.out, f"g23_{a.arm}_{a.init}" + (f"_T{a.T:g}" if a.T != 1 else "") + (f"_pc{a.pcs}" if a.pcs else "") + f"_d{a.d}_s{a.seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    tr = torch.from_numpy(np.fromfile(os.path.join(a.data, "train.bin"), dtype=np.uint8).astype(np.int64)); va = torch.from_numpy(np.fromfile(os.path.join(a.data, "val.bin"), dtype=np.uint8).astype(np.int64))
    pp = os.path.join(a.out, f"g23_parent_d{a.d}_L{a.layers}_n{a.parent_steps}_s{a.seed}"); os.makedirs(pp, exist_ok=True)
    par = GPT(a.d, a.layers, a.heads, a.ctx, a.seed).to(dev)
    if os.path.exists(os.path.join(pp, "model.pt")): par.load_state_dict(torch.load(os.path.join(pp, "model.pt"), map_location=dev)); pinfo = json.load(open(os.path.join(pp, "final.json")))
    else:   # train the parent once (ordinary next-byte training), shared by every arm with this seed
        opt = torch.optim.AdamW(par.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1); g = torch.Generator().manual_seed(a.seed + 50); pc = []
        for s in range(a.parent_steps):
            for gr in opt.param_groups: gr["lr"] = a.lr * min(1, (s + 1) / 200)
            x, y = batch(tr, a.batch, a.ctx, g); x, y = x.to(dev), y.to(dev); loss = F.cross_entropy(par(x).reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(par.parameters(), 1.0); opt.step()
            if (s + 1) % 500 == 0: pc.append([s + 1, bpb(par, va, a.ctx)])
        pinfo = {"val_bpb": bpb(par, va, a.ctx), "curve": pc}; json.dump(pinfo, open(os.path.join(pp, "final.json"), "w")); torch.save(par.state_dict(), os.path.join(pp, "model.pt"))
    par.eval()
    st = GPT(a.d, a.layers, a.heads, a.ctx, a.seed if a.init == "same" else a.seed + 100).to(dev); opt = torch.optim.AdamW(st.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1)
    g = torch.Generator().manual_seed(a.seed + 1); J = Junk(tr, a.seed + 2); curve = [[0, bpb(st, va, a.ctx)]]; t0 = time.time()
    U = mu = pc_var = None
    if a.pcs:
        with torch.no_grad():
            Xp = J.make(a.arm if a.arm not in ("labels", "real", "junk+labels") else "junk", 256, a.ctx) if a.arm not in ("labels", "real") else batch(tr, 256, a.ctx, torch.Generator().manual_seed(99))[0]
            Z = par(Xp.to(dev)).reshape(-1, 256); Z = Z - Z.mean(-1, keepdim=True); mu = Z.mean(0)
            _, S, Vh = torch.linalg.svd(Z - mu, full_matrices=False); U = Vh[:a.pcs].T; pc_var = round(float((S[:a.pcs] ** 2).sum() / (S ** 2).sum()), 4)
    def kd(x):
        with torch.no_grad():
            x = x.to(dev); z = par(x)
            if U is not None: z = z - z.mean(-1, keepdim=True); z = mu + ((z - mu) @ U) @ U.T
            t = F.log_softmax(z / a.T, -1)
        return F.kl_div(F.log_softmax(st(x) / a.T, -1).reshape(-1, 256), t.reshape(-1, 256), log_target=True, reduction="batchmean") * a.T ** 2
    def lab(n): x, y = batch(tr, n, a.ctx, g); x, y = x.to(dev), y.to(dev); return F.cross_entropy(st(x).reshape(-1, 256), y.reshape(-1))
    for s in range(a.steps):
        for gr in opt.param_groups: gr["lr"] = a.lr * min(1, (s + 1) / 200)
        if a.arm == "labels": loss = lab(a.batch)
        elif a.arm == "real": loss = kd(batch(tr, a.batch, a.ctx, g)[0])
        elif a.arm == "junk+labels": loss = kd(J.make("junk", a.batch // 2, a.ctx)) + lab(a.batch // 2)
        else: loss = kd(J.make(a.arm, a.batch, a.ctx))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0); opt.step()
        if (s + 1) % 100 == 0: curve.append([s + 1, bpb(st, va, a.ctx)])
    res = {"pcs": a.pcs, "pc_var": pc_var, "arm": a.arm, "init": a.init, "T": a.T, "seed": a.seed, "parent_bpb": pinfo["val_bpb"], "final_bpb": curve[-1][1], "best_bpb": min(c[1] for c in curve),
           "steps_to_parent_plus_0.3": next((c[0] for c in curve if c[1] <= pinfo["val_bpb"] + 0.3), None), "sec": round(time.time() - t0, 1), "curve": curve}
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

if __name__ == "__main__":
    main()
