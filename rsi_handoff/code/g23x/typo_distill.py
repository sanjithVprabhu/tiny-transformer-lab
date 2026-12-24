"""G23x (add-on, not part of the repo): "learning from nonsense" on TEXT, with nonsense that is wrong in specific,
systematic ways -- spelling mistakes, bad grammar, broken spacing, casing, punctuation, ciphers -- instead of G23's
random junk.

Same setup as the repo's G23 (absurd_text.py, colab profile): a byte-level GPT parent trained on English prose
(the parent is REUSED read-only from the suite's results), and a fresh student that never reads clean text:
it only copies the parent's next-byte distribution on CORRUPTED text. The questions:
  1. Does a student that only ever saw the parent's answers on misspelt / ungrammatical text learn clean English?
     (bits per byte on clean held-out text, lower is better; compare labels 2.07, real 2.05, G23 junk 2.19)
  2. Does it learn to CORRECT? On held-out text with typos, how well does it predict the CLEAN next byte,
     especially just after a typo? Does it prefer the correctly spelt word, and the grammatical sentence,
     in minimal pairs?
  3. The decisive control: "messy_labels" trains on the same messy text with ordinary next-byte labels (no parent).
     That student learns to reproduce the mistakes. If the distilled student instead learns clean English and
     corrects errors, the parent's answers carry the correction.

Nothing in C:\\ttl\\repo is modified; the repo is only imported. Output goes to C:\\ttl\\addons\\g23x\\results.
Respects C:\\ttl\\PAUSED (the friend's PAUSE / STOP buttons): it frees the GPU and waits, then redoes the run.
"""
import argparse, json, math, os, re, sys, time, traceback
import numpy as np, torch, torch.nn.functional as F

REPO = r"C:\ttl\repo\gpu"; sys.path.insert(0, REPO)
from absurd_text import GPT, batch, bpb   # read-only import of the suite's model and helpers

FLAG = r"C:\ttl\PAUSED"; HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results")
CFG = dict(d=256, layers=4, heads=4, ctx=128, parent_steps=8000, steps=3000, batch=64, lr=1e-3)   # = the suite's colab G23ARGS

class Paused(Exception): pass
def check_pause():
    if os.path.exists(FLAG): raise Paused()

# ---------------------------------------------------------------- corruptions (systematic, text-specific "nonsense")
KB = "qwertyuiop asdfghjkl zxcvbnm".split()
NB = {}
for r, row in enumerate(KB):
    for i, ch in enumerate(row):
        n = [row[j] for j in (i - 1, i + 1) if 0 <= j < len(row)]
        for rr in (r - 1, r + 1):
            if 0 <= rr < 3: n += [KB[rr][j] for j in (i - 1, i, i + 1) if 0 <= j < len(KB[rr])]
        NB[ch] = n
def _nb(c, rng):
    lo = c.lower()
    if lo not in NB: return c
    x = NB[lo][rng.integers(len(NB[lo]))]; return x.upper() if c.isupper() else x

def sub(t, p, rng): return "".join(_nb(c, rng) if c.isalpha() and c.isascii() and rng.random() < p else c for c in t)
def drop(t, p, rng): return "".join("" if c.isalpha() and rng.random() < p else c for c in t)
def double(t, p, rng): return "".join(c + c if c.isalpha() and rng.random() < p else c for c in t)
def _words(t, f):   # apply f to each whitespace-separated token, keeping the whitespace
    return "".join(f(w) if w.strip() else w for w in re.split(r"(\s+)", t))
def transpose(t, p, rng):
    def f(w):
        if len(w) < 3 or not w.isalpha() or rng.random() >= p: return w
        i = int(rng.integers(len(w) - 1)); return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    return _words(t, f)
RULES = [("ie", "ei"), ("ei", "ie"), ("ph", "f"), ("ck", "k"), ("tion", "shun"), ("ous", "us"), ("ence", "ance"), ("ance", "ence"),
         ("ible", "able"), ("able", "ible"), ("ight", "ite"), ("ough", "uff"), ("wh", "w"), ("kn", "n"), ("mm", "m"), ("ll", "l"),
         ("ss", "s"), ("tt", "t"), ("rr", "r"), ("pp", "p"), ("ea", "ee"), ("oo", "u"), ("ise", "ize"), ("our", "or"), ("er", "re"), ("ly", "ley")]
CONF = {"their": "there", "there": "their", "they're": "their", "your": "you're", "its": "it's", "then": "than", "than": "then",
        "to": "too", "too": "to", "affect": "effect", "effect": "affect", "lose": "loose", "accept": "except", "were": "where",
        "where": "were", "whose": "who's", "quiet": "quite", "quite": "quiet", "of": "off", "loose": "lose", "weather": "whether"}
def misspell(t, p, rng):
    def f(w):
        if rng.random() >= p: return w
        lo = w.lower()
        if lo in CONF: x = CONF[lo]; return x.capitalize() if w[:1].isupper() else x
        ok = [(a, b) for a, b in RULES if a in w]
        if not ok: return w
        a, b = ok[rng.integers(len(ok))]; return w.replace(a, b, 1)
    return _words(t, f)
def case(t, p, rng):
    def f(w):
        if rng.random() >= p: return w
        k = rng.integers(4)
        return w.upper() if k == 0 else w.lower() if k == 1 else w.swapcase() if k == 2 else "".join(c.upper() if i % 2 else c.lower() for i, c in enumerate(w))
    return _words(t, f)
def spacing(t, p, rng):
    out = []
    for c in t:
        if c == " " and rng.random() < p: continue                 # glue words together
        out.append(c)
        if c.isalpha() and rng.random() < p / 6: out.append(" ")   # split a word
    return "".join(out)
PUN = set(".,;:!?'\"()-@")
def punct(t, p, rng):
    out = []
    for c in t:
        if c in PUN and rng.random() < 0.8: continue
        out.append(c)
        if c == " " and rng.random() < p: out.append(",. ;"[rng.integers(4)] + " ")
    return "".join(out)
AGREE = {"is": "are", "are": "is", "was": "were", "were": "was", "has": "have", "have": "has", "does": "do", "do": "does",
         "a": "an", "an": "a", "this": "these", "these": "this", "that": "those", "those": "that", "much": "many", "many": "much",
         "he": "him", "him": "he", "she": "her", "they": "them", "them": "they", "we": "us", "who": "whom", "fewer": "less"}
PREP = ["in", "on", "at", "of", "to", "for", "with", "by", "from", "into"]
def grammar(t, p, rng):
    def f(w):
        if rng.random() >= p: return w
        lo = w.lower()
        if lo in ("the", "a", "an") and rng.random() < 0.4: return ""                      # dropped article
        if lo in AGREE: x = AGREE[lo]; return x.capitalize() if w[:1].isupper() else x     # agreement / case errors
        if lo in PREP: return PREP[rng.integers(len(PREP))]                                  # wrong preposition
        if lo.endswith("ed") and len(lo) > 4: return w[:-2] + ("ing" if rng.random() < 0.5 else "s")   # wrong tense
        if lo.endswith("ing") and len(lo) > 5: return w[:-3] + "ed"
        if lo.endswith("s") and len(lo) > 4 and lo.isalpha(): return w[:-1]                  # dropped plural / 3rd person -s
        return w
    return _words(t, f)
def wordorder(t, p, rng):
    ws = t.split(" ")
    for i in range(len(ws) - 1):
        if rng.random() < p: ws[i], ws[i + 1] = ws[i + 1], ws[i]
    return " ".join(ws)
def cipher(t, p, rng): return "".join(chr((ord(c) - 97 + 1) % 26 + 97) if "a" <= c <= "z" else chr((ord(c) - 65 + 1) % 26 + 65) if "A" <= c <= "Z" else c for c in t)
def reverse(t, p, rng): return _words(t, lambda w: w[::-1])
def messy(t, p, rng):   # realistic sloppy human writing: a little of everything
    t = misspell(t, 0.08, rng); t = grammar(t, 0.08, rng); t = transpose(t, 0.04, rng); t = sub(t, 0.015, rng)
    t = drop(t, 0.008, rng); t = double(t, 0.008, rng); t = case(t, 0.02, rng); t = spacing(t, 0.02, rng); return punct(t, 0.01, rng) if rng.random() < 0.3 else t

ARMS = {  # name: (corruption, strength)
    "typo05": (sub, 0.05), "typo15": (sub, 0.15), "typo30": (sub, 0.30), "transpose": (transpose, 0.15), "drop": (drop, 0.05),
    "double": (double, 0.05), "misspell": (misspell, 0.25), "case": (case, 0.25), "spacing": (spacing, 0.2), "punct": (punct, 0.05),
    "grammar": (grammar, 0.35), "wordorder": (wordorder, 0.2), "cipher": (cipher, 0), "reverse": (reverse, 0), "messy": (messy, 0)}

def make_pool(arm, tr_bytes, n, ctx, seed):
    fn, p = ARMS[arm]; rng = np.random.default_rng(seed); out = np.full((n, ctx), 32, dtype=np.int64); L = len(tr_bytes)
    for i in range(n):
        k = int(rng.integers(0, L - 3 * ctx)); t = tr_bytes[k: k + 3 * ctx].decode("utf-8", "ignore")
        t = t[t.find(" ") + 1:]   # start at a word boundary
        b = fn(t, p, rng).encode("utf-8")[:ctx]; out[i, :len(b)] = np.frombuffer(b, dtype=np.uint8)
    return torch.from_numpy(out)

# ---------------------------------------------------------------- correction tests on held-out text (read-only)
@torch.no_grad()
def seq_logp(m, seqs, ctx, dev):
    """Sum of log2 p over each byte sequence (teacher-forced), sequences padded with spaces to ctx."""
    out = []
    for i in range(0, len(seqs), 128):
        ch = seqs[i:i + 128]; X = torch.full((len(ch), ctx), 32, dtype=torch.long); Ln = []
        for j, s in enumerate(ch): s = s[:ctx]; X[j, :len(s)] = torch.tensor(list(s)); Ln.append(len(s))
        X = X.to(dev); lp = F.log_softmax(m(X[:, :-1]).float(), -1).gather(-1, X[:, 1:, None])[..., 0] / math.log(2)
        for j, n in enumerate(Ln): out.append(float(lp[j, :n - 1].sum()))
    return out

def build_tests(va_bytes, ctx, n=1500, seed=0):
    rng = np.random.default_rng(seed); L = len(va_bytes); T = {"spell": [], "grammar": [], "order": []}
    while min(len(v) for v in T.values()) < n:
        k = int(rng.integers(0, L - 2 * ctx)); t = va_bytes[k: k + 2 * ctx].decode("ascii", "ignore"); t = t[t.find(" ") + 1:]
        b = t.encode()[:ctx]; t = b.decode(); ws = list(re.finditer(r"[A-Za-z]+", t)); ws = [w for w in ws if w.start() > ctx // 3 and w.end() < len(t) - 8]
        if not ws: continue
        # spelling: same-length misspelling (keyboard substitution or transposition) of a word of 4+ letters
        cand = [w for w in ws if len(w.group()) >= 4]
        if cand and len(T["spell"]) < n:
            w = cand[rng.integers(len(cand))]; s = w.group(); i = int(rng.integers(1, len(s) - 1))
            bad = s[:i] + _nb(s[i], rng) + s[i + 1:] if rng.random() < 0.5 else s[:i] + s[i + 1] + s[i] + s[i + 2:]
            if bad != s and bad.lower() != s.lower(): T["spell"].append((b, (t[:w.start()] + bad + t[w.end():]).encode()))
        # grammar: agreement / determiner / pronoun swap; both versions cut to the same continuation
        cand = [w for w in ws if w.group().lower() in AGREE]
        if cand and len(T["grammar"]) < n:
            w = cand[rng.integers(len(cand))]; s = w.group(); x = AGREE[s.lower()]; x = x.capitalize() if s[0].isupper() else x
            bad = (t[:w.start()] + x + t[w.end():]).encode(); Lm = min(len(b), len(bad)); T["grammar"].append((b[:Lm], bad[:Lm]))
        # word order: swap two adjacent words (same length, same letters)
        if len(ws) > 2 and len(T["order"]) < n:
            j = int(rng.integers(len(ws) - 1)); a, c = ws[j], ws[j + 1]
            if t[a.end():c.start()] == " " and a.group().lower() != c.group().lower():
                T["order"].append((b, (t[:a.start()] + c.group() + " " + a.group() + t[c.end():]).encode()))
    return {k: v[:n] for k, v in T.items()}

@torch.no_grad()
def evaluate(m, va, va_bytes, ctx, dev, tests):
    m.eval(); res = {"clean_bpb": bpb(m, va, ctx)}
    # robustness / correction: noisy input (10% keyboard typos), CLEAN targets
    g = torch.Generator().manual_seed(1); x, y = batch(va, 256, ctx, g); rng = np.random.default_rng(1)
    xn = x.clone(); typo = torch.zeros_like(x, dtype=torch.bool)
    for i in range(x.shape[0]):
        for j in range(ctx):
            c = int(x[i, j])
            if 97 <= c <= 122 and rng.random() < 0.10: xn[i, j] = ord(_nb(chr(c), rng)); typo[i, j] = xn[i, j] != c
    xs, ys, xns = x.to(dev), y.to(dev), xn.to(dev)
    ce_clean = F.cross_entropy(m(xs).reshape(-1, 256).float(), ys.reshape(-1), reduction="none").view(x.shape) / math.log(2)
    ce_noisy = F.cross_entropy(m(xns).reshape(-1, 256).float(), ys.reshape(-1), reduction="none").view(x.shape) / math.log(2)
    # positions within 3 bytes after a typo (the model has seen the error and must still predict the right continuation)
    after = torch.zeros_like(typo)
    for k in range(0, 3): after[:, k:] |= typo[:, :ctx - k]
    after = after.to(dev)
    # also: at the typo itself, the target y[j-1] = x[j] -> does the model keep predicting the CLEAN letter even though it will see a wrong one? (n/a)
    res["noisy_in_bpb"] = round(float(ce_noisy.mean()), 4); res["clean_in_bpb_same_windows"] = round(float(ce_clean.mean()), 4)
    res["after_typo_bpb"] = round(float(ce_noisy[after].mean()), 4); res["after_typo_bpb_if_clean"] = round(float(ce_clean[after].mean()), 4)
    res["typo_penalty"] = round(res["after_typo_bpb"] - res["after_typo_bpb_if_clean"], 4)   # extra bits a typo costs (lower = more robust)
    for k, pairs in tests.items():   # minimal pairs: fraction where the correct version is more probable
        a = seq_logp(m, [p[0] for p in pairs], ctx, dev); b = seq_logp(m, [p[1] for p in pairs], ctx, dev)
        res[f"{k}_pref"] = round(float(np.mean([u > v for u, v in zip(a, b)])), 4)
    m.train(); return res

# ---------------------------------------------------------------- waves & frequencies (observed during training)
BYTE_CLASSES = None
def byte_classes():
    global BYTE_CLASSES
    if BYTE_CLASSES is None:
        b = np.arange(256); ch = lambda f: np.array([f(chr(x)) for x in b], dtype=float)
        BYTE_CLASSES = {"space": ch(lambda c: c == " "), "vowel": ch(lambda c: c in "aeiouAEIOU"), "consonant": ch(lambda c: c.isalpha() and c.isascii() and c not in "aeiouAEIOU"),
                        "capital": ch(lambda c: c.isupper() and c.isascii()), "digit": ch(lambda c: c.isdigit() and c.isascii()), "punctuation": ch(lambda c: c in ".,;:!?'\"()-@"), "newline": ch(lambda c: c == "\n")}
    return BYTE_CLASSES

def _r2(x, y):
    X = np.column_stack([np.ones(len(y)), x]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    return float(1 - (e @ e) / max(((y - y.mean()) ** 2).sum(), 1e-12))

@torch.no_grad()
def parent_modes(par, X, k=16):
    """The parent's 'noise modes': principal directions of its answers (centred logits) on the given inputs, with
    the share of variance each carries and a readable label (best byte class, R^2)."""
    Z = par(X).float().reshape(-1, 256); Z = Z - Z.mean(-1, keepdim=True); mu = Z.mean(0)
    _, S, Vh = torch.linalg.svd(Z - mu, full_matrices=False); var = (S ** 2) / (S ** 2).sum()
    V = Vh[:k]; cls = byte_classes(); rows = []
    for i in range(k):
        v = V[i].cpu().numpy().astype(np.float64); o = {c: _r2(f, v) for c, f in cls.items()}; best = max(o, key=o.get); order = np.argsort(v)
        show = lambda j: chr(j) if 32 < j < 127 else ("_" if j == 32 else f"\\x{j:02x}")
        rows.append({"mode": i + 1, "var": round(float(var[i]), 4), "label": best, "r2": round(o[best], 3),
                     "up": "".join(show(int(j)) for j in order[::-1][:8]), "down": "".join(show(int(j)) for j in order[:8])})
    return mu, V, {"top4_var": round(float(var[:4].sum()), 4), "top16_var": round(float(var[:16].sum()), 4), "modes": rows}

def spectrum_peaks(sig, n=3):
    """sig: (..., T) -> power spectrum along T averaged over the rest; returns top periods and the share of power in them."""
    s = sig - sig.mean(-1, keepdims=True); P = (np.abs(np.fft.rfft(s, axis=-1)) ** 2).reshape(-1, s.shape[-1] // 2 + 1).mean(0); P[0] = 0
    T = s.shape[-1]; top = np.argsort(P)[::-1][:n]; tot = P.sum() or 1.0
    return {"periods": [round(T / k, 1) for k in top if k > 0], "peak_share": round(float(P[top].sum() / tot), 3),
            "low_freq_share": round(float(P[1:max(2, T // 16)].sum() / tot), 3)}

@torch.no_grad()
def waves(st, par, xv, mu, V):
    """Snapshot of the student's waves vs the parent's, on clean held-out text xv (B, T):
       pos_*      spectrum of the learned position table along position (periodic position codes)
       mode_corr  per parent mode: correlation of student vs parent coefficients on clean text (did that mode transfer?)
       rhythm     spectrum along the sentence of the top-4 mode coefficients (e.g. the word rhythm, period ~5-6 bytes)"""
    st.eval(); out = {}
    for nm, m in (("student", st), ("parent", par)):
        Pt = m.P.detach().float().cpu().numpy().T   # (d, ctx)
        out[f"pos_{nm}"] = spectrum_peaks(Pt)
    Zs = st(xv).float(); Zp = par(xv).float(); B, T, _ = Zs.shape
    cs = ((Zs - Zs.mean(-1, keepdim=True)).reshape(-1, 256) - mu) @ V.T; cp = ((Zp - Zp.mean(-1, keepdim=True)).reshape(-1, 256) - mu) @ V.T
    corr = [float(torch.corrcoef(torch.stack([cs[:, i], cp[:, i]]))[0, 1]) for i in range(V.shape[0])]
    out["mode_corr"] = [round(c, 3) for c in corr]; out["mode_corr_1_4"] = round(float(np.mean(corr[:4])), 3); out["mode_corr_5_16"] = round(float(np.mean(corr[4:])), 3)
    for nm, c in (("student", cs), ("parent", cp)):
        out[f"rhythm_{nm}"] = spectrum_peaks(c[:, :4].reshape(B, T, 4).permute(0, 2, 1).cpu().numpy())
    st.train(); return out

# ---------------------------------------------------------------- one run
def load_data():
    tr = np.fromfile(os.path.join(REPO, "data", "prose", "train.bin"), dtype=np.uint8); va = np.fromfile(os.path.join(REPO, "data", "prose", "val.bin"), dtype=np.uint8)
    return torch.from_numpy(tr.astype(np.int64)), torch.from_numpy(va.astype(np.int64)), tr.tobytes(), va.tobytes()

def parent(seed, dev):
    c = CFG; pp = os.path.join(REPO, "results", f"g23_parent_d{c['d']}_L{c['layers']}_n{c['parent_steps']}_s{seed}")
    par = GPT(c["d"], c["layers"], c["heads"], c["ctx"], seed).to(dev); par.load_state_dict(torch.load(os.path.join(pp, "model.pt"), map_location=dev)); par.eval()
    return par, json.load(open(os.path.join(pp, "final.json")))

def run(arm, seed, init, data, tests, dev):
    c = CFG; name = f"g23x_{arm}_{init}_s{seed}"; od = os.path.join(OUT, name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): return
    tr, va, trb, vab = data; par, pinfo = parent(seed, dev)
    base = arm[:-7] if arm.endswith("_labels") else arm   # messy_labels: ordinary training on messy text
    pool = make_pool(base, trb, 16384, c["ctx"] + (1 if arm.endswith("_labels") else 0), seed + 2)
    sseed = seed if init == "same" else seed + 100
    st = GPT(c["d"], c["layers"], c["heads"], c["ctx"], sseed).to(dev)
    opt = torch.optim.AdamW(st.parameters(), lr=c["lr"], betas=(0.9, 0.98), weight_decay=0.1); g = torch.Generator().manual_seed(seed + 1)
    curve = [[0, bpb(st, va, c["ctx"])]]; t0 = time.time()
    xin = pool[:64, :c["ctx"]].to(dev); mu, V, pm = parent_modes(par, xin)            # the parent's noise modes on THIS kind of nonsense
    xv = batch(va, 32, c["ctx"], torch.Generator().manual_seed(7))[0].to(dev)       # fixed clean held-out text
    wv = [[0, waves(st, par, xv, mu, V)]]
    for s in range(c["steps"]):
        for gr in opt.param_groups: gr["lr"] = c["lr"] * min(1, (s + 1) / 200)
        xb = pool[torch.randint(0, len(pool), (c["batch"],), generator=g)].to(dev)
        if arm.endswith("_labels"):
            loss = F.cross_entropy(st(xb[:, :-1]).reshape(-1, 256), xb[:, 1:].reshape(-1))
        else:
            with torch.no_grad(): t = F.log_softmax(par(xb), -1)
            loss = F.kl_div(F.log_softmax(st(xb), -1).reshape(-1, 256), t.reshape(-1, 256), log_target=True, reduction="batchmean")
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0); opt.step()
        if (s + 1) % 100 == 0: check_pause(); curve.append([s + 1, bpb(st, va, c["ctx"])])
        if (s + 1) % 500 == 0: wv.append([s + 1, waves(st, par, xv, mu, V)])
    ev = evaluate(st, va, vab, c["ctx"], dev, tests); torch.save(st.state_dict(), os.path.join(od, "model.pt"))
    json.dump({"parent_modes_on_this_input": pm, "snapshots": wv}, open(os.path.join(od, "waves.json"), "w"), indent=1)
    sample = bytes(pool[0, :120].tolist()).decode("utf-8", "ignore")
    res = {"arm": arm, "init": init, "seed": seed, "parent_bpb": pinfo["val_bpb"], "final_bpb": curve[-1][1], "best_bpb": min(r[1] for r in curve),
           **ev, "train_sample": sample, "parent_top4_var": pm["top4_var"], "parent_top16_var": pm["top16_var"],
           "waves_final": {k: wv[-1][1][k] for k in ("mode_corr_1_4", "mode_corr_5_16", "pos_student", "pos_parent", "rhythm_student", "rhythm_parent")}, "sec": round(time.time() - t0, 1), "curve": curve}
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

def eval_existing(data, tests, dev):
    """The same correction tests on the parents and the suite's own G23 students (read-only), as references."""
    tr, va, trb, vab = data; c = CFG; p = os.path.join(OUT, "reference_evals.json")
    done = json.load(open(p)) if os.path.exists(p) else {}
    names = [f"g23_parent_d256_L4_n8000_s{s}" for s in range(3)] + [f"g23_{a}_d256_s{s}" for a in ("labels_same", "real_same", "junk_same", "salad_same", "shuffle_same", "letters_same") for s in range(3)]
    for nm in names:
        if nm in done: continue
        f = os.path.join(REPO, "results", nm, "model.pt")
        if not os.path.exists(f): continue
        check_pause(); s = int(nm[-1]); m = GPT(c["d"], c["layers"], c["heads"], c["ctx"], s).to(dev)
        m.load_state_dict(torch.load(f, map_location=dev)); done[nm] = evaluate(m, va, vab, c["ctx"], dev, tests)
        json.dump(done, open(p, "w"), indent=1); print(nm, done[nm], flush=True); del m

def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arms", default="")
    a = ap.parse_args(); dev = "cuda"; os.makedirs(OUT, exist_ok=True)
    data = load_data(); tests = build_tests(data[3], CFG["ctx"])
    if a.smoke:
        for arm in ARMS: print(f"--- {arm}:", make_pool(arm, data[2], 1, 120, 5)[0].tolist() and bytes(make_pool(arm, data[2], 1, 120, 5)[0].tolist()).decode("utf-8", "ignore"))
        CFG["steps"] = 200; OUT = os.path.join(HERE, "smoke")
        os.makedirs(OUT, exist_ok=True); run("messy", 0, "same", data, tests, dev); run("messy_labels", 0, "same", data, tests, dev); return
    arms = a.arms.split(",") if a.arms else ["messy", "messy_labels", "typo05", "typo15", "typo30", "misspell", "grammar", "transpose", "drop",
                                             "double", "case", "spacing", "punct", "wordorder", "cipher", "reverse"]
    jobs = [("ref", None, None)] + [(arm, s, "same") for s in range(3) for arm in arms] + [("messy", s, "diff") for s in range(3)]
    for arm, s, ini in jobs:
        while True:
            while os.path.exists(FLAG): time.sleep(60)     # friend pressed PAUSE / STOP: GPU stays free until RESUME
            try:
                if arm == "ref": eval_existing(data, tests, dev)
                else: run(arm, s, ini, data, tests, dev)
                break
            except Paused: print("paused by the PAUSED flag; freeing the GPU and waiting", flush=True)
            except Exception: traceback.print_exc(); print("FAILED", arm, s, ini, flush=True); break
            finally: torch.cuda.empty_cache()
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
