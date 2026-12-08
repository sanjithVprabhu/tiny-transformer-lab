"""The seven skills of the CPU study (plus an unlearnable noise flavour), for the GPU tests.

Each item is (prompt, answer). Text is encoded as bytes (vocab 256) so no tokenizer is needed; merge_lm.py uses GPT-2's
own tokenizer instead. Loss is taken on the answer only.
  add      "47+38="      -> worked two-number addition       add3     "12+34+21=" -> worked three-number addition
  reverse  "4821="       -> "1284"                           sort     "9 3 7 1="  -> "1 3 7 9"
  digitsum "3+7+1+9="    -> "20"                             affine   "=47"       -> "%02d" % ((3*47+7) % 100)
  swap     "47 82="      -> "82 47"                          noise    "47 so="    -> two random digits (unlearnable)
"""
import contextlib
import numpy as np, torch

def amp(dev):
    """bf16 autocast on GPUs that support it (A100, L4, H100); plain fp32 elsewhere (T4 on free Colab/Kaggle, CPU)."""
    if dev == "cuda" and torch.cuda.is_bf16_supported(): return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()

def add(r):
    a, b = r.integers(10, 100, 2); ua, ub = a % 10, b % 10; c = (ua + ub) // 10
    return f"{a}+{b}=", f"{ua}+{ub}={ua+ub} carry {c} {a//10}+{b//10}+{c}={a//10+b//10+c} so {a+b}"
def add3(r):
    a, b, d = r.integers(10, 100, 3); u = a % 10 + b % 10 + d % 10; c = u // 10
    return f"{a}+{b}+{d}=", f"{a%10}+{b%10}+{d%10}={u} carry {c} {a//10}+{b//10}+{d//10}+{c}={a//10+b//10+d//10+c} so {a+b+d}"
def reverse(r): a = int(r.integers(1000, 10000)); return f"{a}=", str(a)[::-1]
def sort_(r): x = r.integers(0, 10, 4); return " ".join(map(str, x)) + "=", " ".join(map(str, sorted(x)))
def digitsum(r): x = r.integers(0, 10, 4); return "+".join(map(str, x)) + "=", str(int(x.sum()))
def affine(r): a = int(r.integers(10, 100)); return f"={a}", "%02d" % ((3 * a + 7) % 100)
def swap(r): a, b = r.integers(10, 100, 2); return f"{a} {b}=", f"{b} {a}"
def noise(r): a = int(r.integers(10, 100)); return f"{a} so=", "%02d" % int(r.integers(0, 100))

GEN = {"add": add, "add3": add3, "reverse": reverse, "sort": sort_, "digitsum": digitsum, "affine": affine, "swap": swap, "noise": noise}
REAL = ["add", "add3", "reverse", "sort", "digitsum", "affine", "swap"]

def gen(f, n, seed): r = np.random.default_rng(seed); return [GEN[f](r) for _ in range(n)]

def make_sets(n_train=3000, n_test=100, seed=0):
    """Train items, unseen test items (affine: half of the 90 inputs held out) and small held-out loss batches."""
    train = {f: gen(f, n_train, seed * 100 + i + 1) for i, f in enumerate(GEN)}
    test = {}
    for i, f in enumerate(REAL):
        seen = set(train[f]); test[f] = [x for x in gen(f, 20 * n_test, seed * 100 + 50 + i) if x not in seen][:n_test]
    # affine is a lookup over only 90 inputs; as in the CPU study it is tested on 45 of them (all seen in training)
    test["affine"] = [(f"={a}", "%02d" % ((3 * a + 7) % 100)) for a in range(10, 100, 2)]
    held = {f: gen(f, 64, seed * 100 + 80 + i) for i, f in enumerate(GEN)}
    return train, test, held

BOS, EOS, PAD = 2, 3, 0       # control bytes never used in the skill text
def enc_bytes(items, device):
    """-> inp, tgt, mask (answer tokens only), as tensors."""
    seqs, pls = [], []
    for p, c in items:
        pt = [BOS] + list(p.encode()); seqs.append(pt + list(c.encode()) + [EOS]); pls.append(len(pt))
    T = max(map(len, seqs)); arr = np.full((len(seqs), T), PAD)
    for i, s in enumerate(seqs): arr[i, :len(s)] = s
    inp, tgt = arr[:, :-1], arr[:, 1:]; m = (tgt != PAD).astype(np.float32)
    for i, pl in enumerate(pls): m[i, :pl - 1] = 0
    t = lambda a, dt: torch.tensor(a, dtype=dt, device=device)
    return t(inp, torch.long), t(tgt, torch.long), t(m, torch.float32)

def masked_loss(logits, tgt, m, per_example=False):
    nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(m)
    if per_example: return (nll * m).sum(1) / m.sum(1).clamp(min=1)
    return (nll * m).sum() / m.sum().clamp(min=1)

@torch.no_grad()
def accuracy_bytes(model, items, device, max_new=40):
    """Greedy decoding, exact match of the whole answer. `model(idx)` must return logits."""
    ok = 0; groups = {}
    for p, c in items: groups.setdefault(len(p), []).append((p, c))
    for _, grp in groups.items():
        idx = torch.tensor([[BOS] + list(p.encode()) for p, _ in grp], device=device); done = torch.zeros(len(grp), dtype=torch.bool, device=device)
        out = []
        for _ in range(max_new):
            nxt = model(idx)[:, -1].argmax(-1); nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
            out.append(nxt); done |= nxt == EOS; idx = torch.cat([idx, nxt[:, None]], 1)
            if done.all(): break
        out = torch.stack(out, 1).tolist()
        for (p, c), row in zip(grp, out):
            row = row[: row.index(EOS)] if EOS in row else row; ok += bytes(row).decode(errors="replace") == c
    return ok / len(items)
