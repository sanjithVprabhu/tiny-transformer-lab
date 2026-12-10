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
    def __init__(s, d, L, H, ctx, seed, pos="free", J=16):
        super().__init__(); torch.manual_seed(seed)
        s.E = nn.Embedding(256, d); s.P = nn.Parameter(torch.randn(ctx, d) * 0.02); s.pos = pos
        if pos != "free":   # G21 frequency tuner on positions: free table + [cos(w_j t), sin(w_j t)] W with J dials (learnable or frozen)
            g = torch.Generator().manual_seed(seed + 7); T0 = torch.exp(torch.rand(J, generator=g) * math.log(ctx)) * 2
            s.w = nn.Parameter(2 * math.pi / T0, requires_grad=pos == "tuner"); s.Wt = nn.Parameter(torch.randn(2 * J, d, generator=g) * 0.02)
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        s.blocks = nn.TransformerEncoder(layer, L, enable_nested_tensor=False); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, 256)
        s.register_buffer("mask", torch.triu(torch.full((ctx, ctx), float("-inf")), 1))
    def forward(s, x):
        T = x.shape[1]; P = s.P[:T]
        if s.pos != "free": ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * s.w[None]; P = P + torch.cat([ang.cos(), ang.sin()], 1) @ s.Wt
        h = s.E(x) + P; return s.head(s.ln(s.blocks(h, mask=s.mask[:T, :T], is_causal=True)))

class RopeBlock(nn.Module):
    def __init__(s, d, H, freqs):
        super().__init__(); s.H, s.dh = H, d // H; s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); s.freqs = freqs
    def rot(s, x, T):   # rotate each (even, odd) pair of a head's channels by angle t * freq_i
        ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * s.freqs[None]; c, sn = ang.cos(), ang.sin()
        x1, x2 = x[..., 0::2], x[..., 1::2]; return torch.stack([x1 * c - x2 * sn, x1 * sn + x2 * c], -1).flatten(-2)
    def forward(s, h):
        B, T, d = h.shape; q, k, v = s.qkv(s.n1(h)).view(B, T, 3, s.H, s.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(s.rot(q, T), s.rot(k, T), v, is_causal=True).transpose(1, 2).reshape(B, T, d)
        h = h + s.o(a); return h + s.ff(s.n2(h))

class RopeGPT(nn.Module):
    """The modern-LLM baseline: rotary position encoding (RoPE, fixed frequencies 10000^(-2i/dh)); pos="rope-tuner"
    makes those rotation frequencies learnable dials (the G21 tuner applied to RoPE)."""
    def __init__(s, d, L, H, ctx, seed, pos="rope"):
        super().__init__(); torch.manual_seed(seed); dh = d // H
        s.freqs = nn.Parameter(10000.0 ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh), requires_grad=pos == "rope-tuner")
        s.E = nn.Embedding(256, d); s.blocks = nn.ModuleList([RopeBlock(d, H, s.freqs) for _ in range(L)]); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, 256)
        s.w = s.freqs
    def forward(s, x):
        h = s.E(x)
        for b in s.blocks: h = b(h)
        return s.head(s.ln(h))

def ctx_ln2(): return math.log(2)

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
    ap.add_argument("--pos", default="free", choices=["free", "tuner", "frozen", "rope", "rope-tuner"], help="student positions: free table, + learnable frequency dials (tuner), + frozen random dials; rope = rotary (modern-LLM baseline), rope-tuner = rotary with learnable frequencies");
    ap.add_argument("--pcs", type=int, default=0, help="G24: copy only the top-K principal noise modes of the parent's answers");
    ap.add_argument("--data", default="data/prose"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = os.path.join(a.out, f"g23_{a.arm}_{a.init}" + (f"_T{a.T:g}" if a.T != 1 else "") + (f"_pc{a.pcs}" if a.pcs else "") + ("" if a.pos == "free" else "_pos" + a.pos) + f"_d{a.d}_s{a.seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    tr = torch.from_numpy(np.fromfile(os.path.join(a.data, "train.bin"), dtype=np.uint8).astype(np.int64)); va = torch.from_numpy(np.fromfile(os.path.join(a.data, "val.bin"), dtype=np.uint8).astype(np.int64))
    pp = os.path.join(a.out, f"g23_parent_d{a.d}_L{a.layers}_n{a.parent_steps}_s{a.seed}"); os.makedirs(pp, exist_ok=True)
    par = GPT(a.d, a.layers, a.heads, a.ctx, a.seed).to(dev)
    if a.arm == "labels" and not os.path.exists(os.path.join(pp, "model.pt")): pinfo = {"val_bpb": None}   # ordinary training needs no parent
    elif os.path.exists(os.path.join(pp, "model.pt")): par.load_state_dict(torch.load(os.path.join(pp, "model.pt"), map_location=dev)); pinfo = json.load(open(os.path.join(pp, "final.json")))
    else:   # train the parent once (ordinary next-byte training), shared by every arm with this seed
        opt = torch.optim.AdamW(par.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1); g = torch.Generator().manual_seed(a.seed + 50); pc = []
        for s in range(a.parent_steps):
            for gr in opt.param_groups: gr["lr"] = a.lr * min(1, (s + 1) / 200)
            x, y = batch(tr, a.batch, a.ctx, g); x, y = x.to(dev), y.to(dev); loss = F.cross_entropy(par(x).reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(par.parameters(), 1.0); opt.step()
            if (s + 1) % 500 == 0: pc.append([s + 1, bpb(par, va, a.ctx)])
        pinfo = {"val_bpb": bpb(par, va, a.ctx), "curve": pc}; json.dump(pinfo, open(os.path.join(pp, "final.json"), "w")); torch.save(par.state_dict(), os.path.join(pp, "model.pt"))
    par.eval()
    sseed = a.seed if a.init == "same" else a.seed + 100
    st = (RopeGPT(a.d, a.layers, a.heads, a.ctx, sseed, a.pos) if a.pos.startswith("rope") else GPT(a.d, a.layers, a.heads, a.ctx, sseed, pos=a.pos)).to(dev); opt = torch.optim.AdamW([q for q in st.parameters() if q.requires_grad], lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1)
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
        if (s + 1) % 100 == 0:
            row = [s + 1, bpb(st, va, a.ctx)]
            if pinfo["val_bpb"] is not None:   # diagnostic: how close the student's predictions on REAL text are to the parent's (KL, bits per byte)
                with torch.no_grad():
                    xv = batch(va, 32, a.ctx, torch.Generator().manual_seed(0))[0].to(dev); st.eval()
                    row.append(round(F.kl_div(F.log_softmax(st(xv), -1).reshape(-1, 256), F.log_softmax(par(xv), -1).reshape(-1, 256), log_target=True, reduction="batchmean").item() / ctx_ln2(), 4)); st.train()
            curve.append(row)
    res = {"pos": a.pos, "pos_periods": sorted(round(float(2 * math.pi / w), 2) for w in st.w.detach().abs().cpu()) if a.pos != "free" else None, "pcs": a.pcs, "pc_var": pc_var, "arm": a.arm, "init": a.init, "T": a.T, "seed": a.seed, "parent_bpb": pinfo["val_bpb"], "final_bpb": curve[-1][1], "best_bpb": min(c[1] for c in curve),
           "final_kl_to_parent": curve[-1][2] if len(curve[-1]) > 2 else None, "curve_cols": ["step", "val_bpb", "kl_to_parent_bits_per_byte"], "steps_to_parent_plus_0.3": next((c[0] for c in curve if c[1] <= pinfo["val_bpb"] + 0.3), None) if pinfo["val_bpb"] else None, "sec": round(time.time() - t0, 1), "curve": curve}
    torch.save(st.state_dict(), os.path.join(od, "model.pt"))   # for the G18 inference benchmark
    json.dump({"kind": "byte_gpt", "d": a.d, "layers": a.layers, "heads": a.heads, "ctx": a.ctx, "pos": a.pos, "arm": a.arm, "seed": a.seed}, open(os.path.join(od, "config.json"), "w"))
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

if __name__ == "__main__":
    main()
