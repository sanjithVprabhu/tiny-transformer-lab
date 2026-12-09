"""G3: building an all-skill model from single-skill models, on a real pretrained language model (default GPT-2 124M).

CPU finding to test (168k-param model, 5 seeds): fixed merges of single-skill updates fail (0-7.5%); learning one mixing
coefficient per skill per NEURON recovers an all-skill model; per-neuron knobs in attention matter more than in the
feed-forward blocks; knock-outs show attention holds a shared reading circuit. Kill criterion: if, here, attention-only
mixing is not clearly better than MLP-only mixing, the shared-reader explanation does not transfer to real models.

Stages (--stage), each cached in results/g3_<tag>_s<seed>/:
  finetune : one all-skill model and 7 single-skill models from the pretrained weights; saves each update (delta) in fp16
  merges   : fixed merges (sum, mean, x0.3/0.5/0.7, TIES) and straight-line paths (add->all, add->sort, add->add of another seed)
  mix      : learn only mixing coefficients C, w = w0 + sum_s C_s * delta_s, at granularity --gran:
               tensor  one coefficient per skill per tensor          neuron  one per skill per output neuron, everywhere
               attn    per neuron in attention only (per tensor elsewhere)   mlp  per neuron in MLP only
               early   per neuron in the first half of the layers           late per neuron in the second half
               random  'neuron', but on random directions of the same size as each delta (control)
  knockout : on the 'neuron' mix, remove one skill's contribution from attention (or MLP) and test every skill;
             also each neuron's selectivity (largest skill share / total)
--tiny runs a 2-layer random GPT-2 on bytes, for smoke tests without downloads.
"""
import argparse, json, os, time, math
import numpy as np, torch
from torch.func import functional_call
import skills as S

def load_model(a, dev):
    from transformers import GPT2Config, GPT2LMHeadModel, AutoModelForCausalLM, AutoTokenizer
    if a.tiny:
        m = GPT2LMHeadModel(GPT2Config(vocab_size=256, n_positions=128, n_embd=64, n_layer=2, n_head=2)); tok = None
    else:
        m = AutoModelForCausalLM.from_pretrained(a.model); tok = AutoTokenizer.from_pretrained(a.model)
    return m.to(dev), tok

class Enc:
    """Prompt/answer encoding with the model's tokenizer (or bytes in --tiny); loss on answer tokens only."""
    def __init__(s, tok, dev): s.tok, s.dev = tok, dev
    def __call__(s, items):
        if s.tok is None: return S.enc_bytes(items, s.dev)
        eos = s.tok.eos_token_id; seqs, pls = [], []
        for p, c in items:
            pt = s.tok.encode(p); seqs.append(pt + s.tok.encode(c) + [eos]); pls.append(len(pt))
        T = max(map(len, seqs)); arr = np.full((len(seqs), T), eos)
        for i, q in enumerate(seqs): arr[i, :len(q)] = q
        inp, tgt = arr[:, :-1], arr[:, 1:]; m = np.zeros(tgt.shape, np.float32)
        for i, (q, pl) in enumerate(zip(seqs, pls)): m[i, pl - 1:len(q) - 1] = 1
        t = lambda x, dt: torch.tensor(x, dtype=dt, device=s.dev)
        return t(inp, torch.long), t(tgt, torch.long), t(m, torch.float32)

@torch.no_grad()
def accuracy(fwd, items, enc, tok, dev, max_new=40):
    if tok is None: return S.accuracy_bytes(lambda idx: fwd(idx), items, dev, max_new)
    ok = 0; eos = tok.eos_token_id; groups = {}
    for p, c in items: groups.setdefault(len(tok.encode(p)), []).append((p, c))
    for _, grp in groups.items():
        idx = torch.tensor([tok.encode(p) for p, _ in grp], device=dev); done = torch.zeros(len(grp), dtype=torch.bool, device=dev); out = []
        for _ in range(max_new):
            nxt = fwd(idx)[:, -1].argmax(-1); nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            out.append(nxt); done |= nxt == eos; idx = torch.cat([idx, nxt[:, None]], 1)
            if done.all(): break
        for (p, c), row in zip(grp, torch.stack(out, 1).tolist()):
            row = row[: row.index(eos)] if eos in row else row; ok += tok.decode(row).strip() == c.strip()
    return ok / len(items)

def logits_fn(model, params=None):
    if params is None: return lambda idx: model(idx).logits
    return lambda idx: functional_call(model, params, (idx,)).logits

def finetune(model, base_sd, base, data, skills_, steps, a, dev, enc, rng):
    model.load_state_dict(base_sd); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    for s in range(steps):
        items = [data[skills_[i]][rng.integers(len(data[skills_[i]]))] for i in rng.integers(0, len(skills_), a.batch)]
        inp, tgt, m = enc(items)
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / steps))
        with S.amp(dev):
            loss = S.masked_loss(model(inp).logits.float(), tgt, m)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return {k: (v.detach() - base[k]).half().cpu() for k, v in model.named_parameters()}

def part_of(name):
    if ".attn." in name: return "attn"
    if ".mlp." in name: return "mlp"
    return "other"
def layer_of(name):
    for t in name.split("."):
        if t.isdigit(): return int(t)
    return -1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["finetune", "merges", "mix", "knockout"])
    ap.add_argument("--model", default="gpt2"); ap.add_argument("--tiny", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gran", default="neuron", choices=["tensor", "neuron", "attn", "mlp", "early", "late", "random"])
    ap.add_argument("--steps_single", type=int, default=1500); ap.add_argument("--steps_all", type=int, default=4000); ap.add_argument("--mix_steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--mix_lr", type=float, default=0.02)
    ap.add_argument("--n_test", type=int, default=100); ap.add_argument("--out", default="results")
    ap.add_argument("--delta_dtype", default="auto", choices=["auto", "fp32", "fp16"], help="precision of the 8 stored skill updates on the GPU; fp16 halves their memory (auto: fp16 below 16 GB)")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tag = "tiny" if a.tiny else a.model.replace("/", "_"); od = os.path.join(a.out, f"g3_{tag}_s{a.seed}"); os.makedirs(od, exist_ok=True)
    model, tok = load_model(a, dev); enc = Enc(tok, dev)
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}            # for resetting before each fine-tune
    base = {k: v.detach().clone() for k, v in model.named_parameters()}                   # tied weights appear once here
    train, test, _ = S.make_sets(n_test=a.n_test, seed=0); test = {f: test[f] for f in S.REAL}
    acc_all = lambda fwd: {f: round(accuracy(fwd, test[f], enc, tok, dev), 3) for f in S.REAL}
    names = ["all"] + S.REAL; dpath = lambda n: os.path.join(od, f"delta_{n}.pt")
    if a.stage == "finetune":
        res = {}
        for n in names:
            if not os.path.exists(dpath(n)):
                t0 = time.time(); d = finetune(model, base_sd, base, train, S.REAL if n == "all" else [n], a.steps_all if n == "all" else a.steps_single, a, dev, enc, rng)
                torch.save(d, dpath(n)); print(n, "trained in", round(time.time() - t0), "s", flush=True)
            d = torch.load(dpath(n)); params = {k: base[k] + d[k].to(dev).float() if k in d else base[k] for k in base}
            res[n] = acc_all(logits_fn(model, params)); print(n, res[n], flush=True)
        json.dump(res, open(os.path.join(od, "finetune_acc.json"), "w"), indent=1); return
    if a.delta_dtype == "auto": a.delta_dtype = "fp16" if dev == "cuda" and torch.cuda.get_device_properties(0).total_memory < 16 * 2 ** 30 else "fp32"
    ddt = torch.float16 if a.delta_dtype == "fp16" else torch.float32     # products with fp32 coefficients / base weights come out fp32
    D = {n: {k: v.to(dev, ddt) for k, v in torch.load(dpath(n)).items()} for n in names}
    keys = [k for k in D["add"] if k in dict(model.named_parameters())]
    build = lambda upd: {k: base[k] + upd[k] if k in upd else base[k] for k in base}
    if a.stage == "merges":
        res = {}
        flatcos = lambda x, y: float(sum((x[k].float() * y[k].float()).sum() for k in keys) / (math.sqrt(sum((x[k].float() ** 2).sum() for k in keys)) * math.sqrt(sum((y[k].float() ** 2).sum() for k in keys))))
        res["cos"] = {p: {q: round(flatcos(D[p], D[q]), 3) for q in names} for p in names}
        Ssum = {k: sum(D[f][k].float() for f in S.REAL) for k in keys}
        def ties(k, frac=0.2):
            T = torch.stack([D[f][k].float() for f in S.REAL]); flat = T.abs().flatten(1); th = flat.quantile(1 - frac, dim=1) if flat.shape[1] < 16_000_000 else flat.kthvalue(int(flat.shape[1] * (1 - frac)), dim=1).values
            T = torch.where(T.abs() >= th.view(-1, *[1] * (T.dim() - 1)), T, torch.zeros_like(T)); sign = torch.sign(T.sum(0)); keep = (torch.sign(T) == sign) & (T != 0)
            return (T * keep).sum(0) / keep.sum(0).clamp(min=1)
        merges = {"sum": Ssum, "mean": {k: v / 7 for k, v in Ssum.items()}, "ties": {k: ties(k) for k in keys}}
        for lam in (0.3, 0.5, 0.7): merges[f"sum x{lam}"] = {k: lam * v for k, v in Ssum.items()}
        res["merges"] = {m: acc_all(logits_fn(model, build(u))) for m, u in merges.items()}
        other = os.path.join(a.out, f"g3_{tag}_s{a.seed + 1}", "delta_add.pt"); paths = {"add->all": ("add", "all"), "add->sort": ("add", "sort")}
        res["paths"] = {}
        for pname, (p, q) in paths.items():
            res["paths"][pname] = {al: acc_all(logits_fn(model, build({k: (1 - al) * D[p][k].float() + al * D[q][k].float() for k in keys}))) for al in (0, 0.25, 0.5, 0.75, 1)}
        if os.path.exists(other):
            Do = {k: v.to(dev).float() for k, v in torch.load(other).items()}
            res["paths"]["add->add(next seed)"] = {al: acc_all(logits_fn(model, build({k: (1 - al) * D["add"][k].float() + al * Do[k] for k in keys}))) for al in (0, 0.25, 0.5, 0.75, 1)}
        json.dump(res, open(os.path.join(od, "merges.json"), "w"), indent=1); print(json.dumps(res["merges"]), flush=True); return
    # ---- learned mixing ----
    pmods = dict(model.named_modules()); nl = max(layer_of(k) for k in keys) + 1
    def neuron_shape(k):
        mod = pmods[k.rsplit(".", 1)[0]]; shp = D["add"][k].shape
        if len(shp) == 2:   # Conv1D (GPT-2) stores (in, out): neurons on the last axis; nn.Linear stores (out, in)
            return (1, shp[1]) if type(mod).__name__ == "Conv1D" else (shp[0], 1)
        return tuple(shp) if len(shp) == 1 else (1,) * len(shp)
    def per_neuron(k, g):
        if part_of(k) == "other": return False
        return {"tensor": False, "neuron": True, "random": True, "attn": part_of(k) == "attn", "mlp": part_of(k) == "mlp",
                "early": layer_of(k) < nl // 2, "late": layer_of(k) >= nl // 2}[g]
    gran = "neuron" if a.stage == "knockout" else a.gran
    Dm = D
    if gran == "random":
        gen = torch.Generator(device=dev).manual_seed(1000 + a.seed)
        Dm = {f: {k: (lambda r: (r * D[f][k].float().norm() / r.norm().clamp(min=1e-12)).to(ddt))(torch.randn(D[f][k].shape, generator=gen, device=dev)) for k in keys} for f in names}
    cpath = os.path.join(od, f"coef_{gran}.pt")
    C = {k: torch.full((7,) + (neuron_shape(k) if per_neuron(k, gran) else (1,) * D["add"][k].dim()), 0.3, device=dev, requires_grad=True) for k in keys}
    mixed = lambda Cc, drop=None, where=None: build({k: sum(Cc[k][i] * Dm[f][k] for i, f in enumerate(S.REAL) if not (drop == f and part_of(k) == where)) for k in keys})
    if a.stage == "mix":
        if os.path.exists(cpath): print("done already:", cpath); return
        for p in model.parameters(): p.requires_grad_(False)
        opt = torch.optim.Adam(list(C.values()), lr=a.mix_lr); curve = []; hit = None; t0 = time.time()
        for s in range(a.mix_steps):
            items = [train[S.REAL[i]][rng.integers(len(train[S.REAL[i]]))] for i in rng.integers(0, 7, a.batch)]
            inp, tgt, m = enc(items)
            for g in opt.param_groups: g["lr"] = a.mix_lr * min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * s / a.mix_steps))
            with S.amp(dev):
                loss = S.masked_loss(functional_call(model, mixed(C), (inp,)).logits.float(), tgt, m)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if (s + 1) % 250 == 0:
                with torch.no_grad(): acc = acc_all(logits_fn(model, mixed(C)))
                curve.append({"step": s + 1, "loss": round(loss.item(), 4), "acc": acc}); print(gran, s + 1, acc, flush=True)
                if hit is None and min(acc.values()) >= 0.9: hit = s + 1
        torch.save({k: v.detach().cpu() for k, v in C.items()}, cpath)
        json.dump({"gran": gran, "n_coef": sum(v.numel() for v in C.values()), "hit": hit, "curve": curve, "sec": round(time.time() - t0)},
                  open(os.path.join(od, f"mix_{gran}.json"), "w"), indent=1); return
    # ---- knock-outs on the neuron mix ----
    Cs = {k: v.to(dev) for k, v in torch.load(cpath).items()}
    with torch.no_grad():
        full = acc_all(logits_fn(model, mixed(Cs))); res = {"full": full}
        for where in ("attn", "mlp"):
            res[f"knockout_{where}"] = {g: acc_all(logits_fn(model, mixed(Cs, g, where))) for g in S.REAL}
        sel = {}
        for where in ("attn", "mlp"):
            rows = torch.cat([Cs[k].abs().reshape(7, -1).T for k in keys if part_of(k) == where and Cs[k][0].numel() > 1])
            s_ = rows.max(1).values / rows.sum(1).clamp(min=1e-12); sel[where] = {"median": round(float(s_.median()), 3), "frac_over_0.5": round(float((s_ > 0.5).float().mean()), 3)}
        res["selectivity"] = sel
    json.dump(res, open(os.path.join(od, "knockout.json"), "w"), indent=1); print(json.dumps(res["selectivity"]), flush=True)

if __name__ == "__main__":
    main()
