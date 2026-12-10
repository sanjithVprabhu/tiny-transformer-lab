"""G20: the same experiment across modalities: text (the LLM baseline, run first), image, video, audio and omni.

One small transformer core; only the input differs:
  text   bytes, next-byte prediction (data/ from prepare_data.py)             metric: validation bits per byte (lower = better)
  image  32x32 pictures cut into 4x4 patches, 10 classes                      metric: test accuracy
         CIFAR-10 (torchvision download) or, offline, generated shapes (10 shape / colour classes)
  video  8 frames of 32x32 with a moving digit or blob, 8 motion directions    metric: test accuracy
         MNIST digits (torchvision) or, offline, generated blobs; tubelets of 2 frames x 8 x 8 pixels
  audio  1-second clips -> spectrogram frames, 10 classes                      metric: test accuracy
         Speech Commands (torchaudio, --audio speechcommands) or generated sounds (tones, chirps, chords, noise)
  omni   one shared model trained on image + video + audio together (a modality tag added to every token)
Arms (identical across modalities):
  base      ordinary learned position embeddings and weights
  sphere    every input token vector and position vector normalised to length 1 (times a learned scale), as in nGPT
  adaptive  position embeddings kept to the waves the model itself keeps using (adaptive_band.py, cosine basis per axis:
            1-D for text and audio, 2-D for image, 3-D for video)
  pot       block weights rounded to sign x 2^e (shift-only multiplies), embeddings float
Every run saves the position embeddings (for the geometry measures: are they a line, a grid, a ring?), model.pt and
config.json (for infer_bench.py), and a learning curve.
Output: results/g20_<modality>_<arm>_d<d>_s<seed>/
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.nn.utils.parametrize as P

# ---------------- data ----------------
def gen_shapes(n, rng):
    """Offline image set: 10 classes = 5 shapes x 2 colour families, random position, size and noise."""
    X = np.zeros((n, 3, 32, 32), np.float32); y = rng.integers(0, 10, n); yy, xx = np.mgrid[0:32, 0:32]
    for i in range(n):
        sh, col = y[i] % 5, y[i] // 5; cx, cy, r = rng.uniform(10, 22), rng.uniform(10, 22), rng.uniform(5, 9)
        d = {0: np.hypot(xx - cx, yy - cy) < r, 1: (np.abs(xx - cx) < r) & (np.abs(yy - cy) < r), 2: (np.abs(xx - cx) + np.abs(yy - cy)) < r,
             3: (np.abs(yy - cy) < r / 3) | (np.abs(xx - cx) < r / 3), 4: (yy > cy - r) & (np.abs(xx - cx) < (yy - cy + r) / 2)}[sh] & (np.abs(xx - cx) < 14) & (np.abs(yy - cy) < 14)
        c = rng.uniform(0.5, 1, 3) * (np.array([1, 0.3, 0.3]) if col == 0 else np.array([0.3, 0.3, 1]))
        X[i] = d[None] * c[:, None, None] + rng.normal(0, 0.15, (3, 32, 32))
    return torch.tensor(X), torch.tensor(y)

def load_image(n_tr, n_te, rng, offline):
    if not offline:
        try:
            import torchvision; tf = torchvision.transforms.ToTensor()
            tr = torchvision.datasets.CIFAR10("data/vision", train=True, download=True, transform=tf); te = torchvision.datasets.CIFAR10("data/vision", train=False, download=True, transform=tf)
            f = lambda ds, n: (torch.stack([ds[i][0] for i in range(n)]), torch.tensor([ds[i][1] for i in range(n)]))
            Xtr, ytr = f(tr, min(n_tr, len(tr))); Xte, yte = f(te, min(n_te, len(te))); m, s = Xtr.mean((0, 2, 3), keepdim=True), Xtr.std((0, 2, 3), keepdim=True)
            return (Xtr - m) / s, ytr, (Xte - m) / s, yte, "cifar10"
        except Exception as e: print("CIFAR-10 unavailable, using generated shapes:", type(e).__name__)
    Xtr, ytr = gen_shapes(n_tr, rng); Xte, yte = gen_shapes(n_te, rng); return Xtr, ytr, Xte, yte, "shapes"

DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
def make_video(n, rng, digits):
    """8 frames; a digit (or blob) moves 2 px per frame in one of 8 directions = the class."""
    V = np.zeros((n, 8, 32, 32), np.float32); y = rng.integers(0, 8, n)
    for i in range(n):
        sprite = digits[rng.integers(len(digits))] if digits is not None else (np.hypot(*np.mgrid[-6:6, -6:6]) < rng.uniform(3, 6)).astype(np.float32)
        h, w = sprite.shape; dx, dy = DIRS[y[i]]; x0, y0 = rng.integers(2, 32 - w - 2) - 7 * dx, rng.integers(2, 32 - h - 2) - 7 * dy
        x0, y0 = int(np.clip(x0, 0, 32 - w - 14)) + (14 if dx < 0 else 0), int(np.clip(y0, 0, 32 - h - 14)) + (14 if dy < 0 else 0)
        for t in range(8):
            xs, ys = x0 + 2 * dx * t, y0 + 2 * dy * t
            if 0 <= xs <= 32 - w and 0 <= ys <= 32 - h: V[i, t, ys:ys + h, xs:xs + w] = np.maximum(V[i, t, ys:ys + h, xs:xs + w], sprite)
        V[i] += rng.normal(0, 0.1, (8, 32, 32))
    return torch.tensor(V), torch.tensor(y)

def load_video(n_tr, n_te, rng, offline):
    digits = None; src = "blobs"
    if not offline:
        try:
            import torchvision; ds = torchvision.datasets.MNIST("data/vision", train=True, download=True)
            digits = [np.array(ds[i][0], np.float32)[4:24, 4:24] / 255.0 for i in range(2000)]; digits = [d[::2, ::2] for d in digits]; src = "mnist-moving"
        except Exception as e: print("MNIST unavailable, using generated blobs:", type(e).__name__)
    Xtr, ytr = make_video(n_tr, rng, digits); Xte, yte = make_video(n_te, rng, digits); return Xtr, ytr, Xte, yte, src

SR = 8000
def gen_sounds(n, rng):
    """Offline audio set: 10 classes (pure tones at 3 pitches, rising / falling chirp, two-note chord, AM tone, noise burst,
    click train, silence + hum) with random phase, level and background noise."""
    t = np.arange(SR) / SR; X = np.zeros((n, SR), np.float32); y = rng.integers(0, 10, n)
    for i in range(n):
        f0 = rng.uniform(0.9, 1.1); k = y[i]
        if k < 3: s = np.sin(2 * np.pi * [300, 700, 1500][k] * f0 * t + rng.uniform(0, 6))
        elif k == 3: s = np.sin(2 * np.pi * (200 + 1200 * t) * f0 * t)
        elif k == 4: s = np.sin(2 * np.pi * (1400 - 1200 * t) * f0 * t)
        elif k == 5: s = np.sin(2 * np.pi * 440 * f0 * t) + np.sin(2 * np.pi * 660 * f0 * t)
        elif k == 6: s = (1 + np.sin(2 * np.pi * 6 * t)) * np.sin(2 * np.pi * 900 * f0 * t)
        elif k == 7: s = rng.normal(0, 1, SR) * ((t > 0.3) & (t < 0.6))
        elif k == 8: s = (np.arange(SR) % int(SR / (8 * f0)) < 20).astype(float)
        else: s = 0.3 * np.sin(2 * np.pi * 60 * t)
        X[i] = rng.uniform(0.3, 1) * s / (np.abs(s).max() + 1e-6) + rng.normal(0, 0.05, SR)
    return torch.tensor(X), torch.tensor(y)

def spectro(W):
    S = torch.stft(W, n_fft=254, hop_length=250, window=torch.hann_window(254), return_complex=True).abs()   # (n, 128, 33)
    S = torch.log1p(S[:, :, :32]).transpose(1, 2); return (S - S.mean()) / (S.std() + 1e-6)                    # (n, 32 frames, 128 bins)

def load_audio(n_tr, n_te, rng, offline, kind):
    if kind == "speechcommands" and not offline:
        try:
            import torchaudio; words = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
            ds = torchaudio.datasets.SPEECHCOMMANDS("data/audio", download=True); X, y = [], []
            for i in range(len(ds)):
                w, sr, lab, *_ = ds[i]
                if lab in words:
                    w = torchaudio.functional.resample(w[0], sr, SR)[:SR]; X.append(F.pad(w, (0, SR - len(w)))); y.append(words.index(lab))
                if len(X) >= n_tr + n_te: break
            X, y = torch.stack(X), torch.tensor(y); return X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:], "speechcommands"
        except Exception as e: print("Speech Commands unavailable, using generated sounds:", type(e).__name__)
    Xtr, ytr = gen_sounds(n_tr, rng); Xte, yte = gen_sounds(n_te, rng); return Xtr, ytr, Xte, yte, "sounds"

# ---------------- model ----------------
def dct(n):
    i = torch.arange(n, dtype=torch.float64); B = torch.cos(math.pi * (i[:, None] + 0.5) * i[None] / n); return (B / B.norm(dim=0, keepdim=True)).float()

class Sphere(nn.Module):
    def __init__(s): super().__init__(); s.scale = nn.Parameter(torch.tensor(1.0))
    def forward(s, W): return s.scale * W / W.norm(dim=-1, keepdim=True).clamp_min(1e-8)

class Core(nn.Module):
    """Shared transformer; `inputs` maps a modality name to (token projection or byte embedding, position grid shape)."""
    def __init__(s, inputs, d, L, H, n_out, causal):
        super().__init__(); s.inputs = inputs; s.causal = causal; s.d = d
        s.proj = nn.ModuleDict({m: (nn.Embedding(256, d) if dim == "bytes" else nn.Linear(dim, d)) for m, (dim, grid) in inputs.items()})
        s.pos = nn.ParameterDict({m: nn.Parameter(torch.randn(int(np.prod(grid)), d) * 0.02) for m, (dim, grid) in inputs.items()})
        s.tag = nn.Parameter(torch.randn(len(inputs), d) * 0.02); s.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        s.blocks = nn.TransformerEncoder(layer, L, enable_nested_tensor=False); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, n_out)
    def forward(s, x, m):
        h = s.proj[m](x) + s.pos[m][: x.shape[1]] + s.tag[list(s.inputs).index(m)]
        if s.causal: h = s.blocks(h, mask=nn.Transformer.generate_square_subsequent_mask(h.shape[1], device=h.device), is_causal=True); return s.head(s.ln(h))
        h = torch.cat([s.cls.expand(len(h), -1, -1), h], 1); return s.head(s.ln(s.blocks(h)[:, 0]))

def tokens(m, X):
    if m == "image": return X.unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(len(X), 64, 48)           # 8 x 8 patches of 3x4x4
    if m == "video": return X.unfold(1, 2, 2).unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 1, 2, 3, 4, 5, 6).reshape(len(X), 64, 128)  # 4 x 4 x 4 tubelets of 2x8x8
    if m == "audio": return spectro(X)                                                                                         # 32 frames x 128 bins
    return X

INPUTS = {"text": ("bytes", (128,)), "image": (48, (8, 8)), "video": (128, (4, 4, 4)), "audio": (128, (32,))}

def wave_basis(grid):
    """Cosine basis over a position grid (Kronecker product per axis); frequency id = index of each basis column."""
    B = dct(grid[0])
    for g in grid[1:]: B = torch.kron(B, dct(g))
    return B

def build(cfg):
    mods = ["image", "video", "audio"] if cfg["modality"] == "omni" else [cfg["modality"]]
    inputs = {m: INPUTS[m] for m in mods}; n_out = 256 if cfg["modality"] == "text" else 10
    model = Core(inputs, cfg["d"], cfg["layers"], cfg["heads"], n_out, causal=cfg["modality"] == "text")
    if cfg["arm"] == "sphere":
        for m in mods:
            P.register_parametrization(model.pos, m, Sphere())
            if inputs[m][0] == "bytes": P.register_parametrization(model.proj[m], "weight", Sphere())
    if cfg["arm"] == "pot":
        from complex_full import Round
        for mod in model.blocks.modules():
            if isinstance(mod, nn.Linear) or isinstance(mod, nn.MultiheadAttention):
                for pn in ("weight", "in_proj_weight"):
                    if isinstance(getattr(mod, pn, None), nn.Parameter): P.register_parametrization(mod, pn, Round("pot"))
    return model, mods

# ---------------- train ----------------
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--modality", default="image", choices=["text", "image", "video", "audio", "omni"])
    ap.add_argument("--arm", default="base", choices=["base", "sphere", "adaptive", "pot"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_train", type=int, default=20000); ap.add_argument("--n_test", type=int, default=2000); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--audio", default="sounds", choices=["sounds", "speechcommands"]); ap.add_argument("--offline", action="store_true"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    name = f"g20_{a.modality}_{a.arm}_d{a.d}_s{a.seed}"; od = os.path.join(a.out, name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    cfg = {"kind": "modal", "modality": a.modality, "arm": a.arm, "d": a.d, "layers": a.layers, "heads": a.heads, "seed": a.seed}
    model, mods = build(cfg); model = model.to(dev); data, sources = {}, {}
    drng = np.random.default_rng(1234)   # the same data for every arm and seed
    for m in mods:
        if m == "text":
            tr = {d_: np.memmap(f"data/{d_}/train.bin", dtype=np.uint8, mode="r") for d_ in ("prose", "code", "maths")}
            va = {d_: np.memmap(f"data/{d_}/val.bin", dtype=np.uint8, mode="r") for d_ in ("prose", "code", "maths")}; data[m] = (tr, va); sources[m] = "prose+code+maths"; continue
        Xtr, ytr, Xte, yte, src = {"image": load_image, "video": load_video}.get(m, lambda *z: load_audio(*z, a.audio))(a.n_train, a.n_test, drng, a.offline)
        data[m] = (tokens(m, Xtr), ytr, tokens(m, Xte), yte); sources[m] = src
    bands = {}
    if a.arm == "adaptive":
        from adaptive_band import AdaptiveBand
        for m in mods:
            B = wave_basis(INPUTS[m][1]).to(dev); bands[m] = AdaptiveBand(B, torch.arange(B.shape[1], device=dev), warmup=300, check=100, cover=0.9, patience=3)
    def text_batch(src, n, r):
        keys = list(src); xs = []
        for _ in range(n):
            arr = src[keys[r.integers(len(keys))]]; i = r.integers(0, len(arr) - 130); xs.append(torch.from_numpy(np.array(arr[i:i + 129], dtype=np.int64)))
        x = torch.stack(xs).to(dev); return x[:, :-1], x[:, 1:]
    @torch.no_grad()
    def evaluate():
        model.eval(); out = {}
        for m in mods:
            if m == "text":
                r = np.random.default_rng(99); tot = 0
                for _ in range(8): x, y = text_batch(data[m][1], 32, r); tot += F.cross_entropy(model(x, m).reshape(-1, 256), y.reshape(-1)).item()
                out[m] = round(tot / 8 / math.log(2), 4)
            else:
                X, y = data[m][2], data[m][3]; ok = 0
                for i in range(0, len(X), 512): ok += (model(X[i:i + 512].to(dev), m).argmax(-1).cpu() == y[i:i + 512]).sum().item()
                out[m] = round(ok / len(X), 4)
        model.train(); return out
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.05); curve = []; t0 = time.time()
    for s in range(a.steps):
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / 300) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        m = mods[s % len(mods)]
        if m == "text": x, y = text_batch(data[m][0], a.batch // 2, rng); loss = F.cross_entropy(model(x, m).reshape(-1, 256), y.reshape(-1))
        else:
            i = torch.from_numpy(rng.integers(0, len(data[m][0]), a.batch)); loss = F.cross_entropy(model(data[m][0][i].to(dev), m), data[m][1][i].to(dev))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        for mm, band in bands.items(): band.step(model.pos[mm].data, s + 1); band.project(model.pos[mm].data)
        if (s + 1) % a.eval_every == 0 or s + 1 == a.steps:
            ev = evaluate(); curve.append([s + 1, ev]); print(name, s + 1, ev, flush=True)
    with torch.no_grad():
        pos = {m: model.pos[m].detach().float().cpu().numpy() for m in mods}
        for m in mods: np.save(os.path.join(od, f"pos_{m}.npy"), pos[m])
        if "text" in mods: np.save(os.path.join(od, "tok_emb.npy"), (model.proj["text"].weight).detach().float().cpu().numpy())
    torch.save(model.state_dict(), os.path.join(od, "model.pt")); json.dump({**cfg, "audio": a.audio, "offline": a.offline}, open(os.path.join(od, "config.json"), "w"))
    res = {**cfg, "data": sources, "final": curve[-1][1], "steps_run": s + 1, "sec": round(time.time() - t0, 1), "curve": curve,
           "bands_kept": {m: len(b.kept()) for m, b in bands.items()} or None}
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
