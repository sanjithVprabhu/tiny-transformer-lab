"""G22: the "absurdity anomaly" hypothesis (Sanjith) -- learn from a trained parent's JUNK, not from right answers.

Hypothesis: the weights that make a trained model right are the same weights that make it produce junk on questions it
knows nothing about, so the junk is a fingerprint of the working machinery. A new model that learns to copy the
parent's answers on absurd questions should pick up the machinery, and so the real skill, quickly.

Testbed: the G17 LLM-style number model (numbers 0..520 are tokens, prompt "a + b =", a, b <= 260).
Parent: trained once here (helix-init arm, accurate) and a weak parent (free arm, partly right).
A student never sees a right answer in the junk arms: it only matches the parent's output distribution (KL) on

  ood     "a + b =" with a, b in 261..520 (numbers the parent never saw as operands; it must answer something)
  format  four random tokens (any numbers, +, = in any order): sentences that mean nothing
  swap    "a = b +" (the right tokens in a broken order)
  noise   four random numbers, no + or =
  junk    a mix of ood, format, swap, noise
Controls / references
  labels  ordinary training on the right answers (train split), no parent
  real    ordinary distillation: parent's distribution on real training questions
  junk+labels   half the batch junk distillation, half right answers (the hypothesis as a helper, not a replacement)
Weak-parent arms (the "where a reliable model goes wrong" reading): distil only on real questions the parent gets
WRONG (wrong), only those it gets RIGHT (right), or all of them (real).
Each arm runs with the student sharing the parent's initial weights (same seed: "same", the subliminal-learning
condition, Cloud et al. 2025) or not ("diff"). Student: the free arm (no wave prior), so any skill comes from the parent.
Measured: test accuracy on the parent's held-out real questions every 100 steps.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_numbers as L

def parent(out, arm, steps, seed, d, layers):
    name = f"g17_{arm}_d{d}_L{layers}_s{seed}"; od = os.path.join(out, "parents_" + str(steps)); p = os.path.join(od, name)
    if not os.path.exists(os.path.join(p, "model.pt")):
        subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_numbers.py"), "--arm", arm, "--d", str(d), "--layers", str(layers),
                               "--steps", str(steps), "--eval_every", str(min(250, steps)), "--seed", str(seed), "--out", od])
    cfg = json.load(open(os.path.join(p, "config.json"))); m = L.build(cfg); m.load_state_dict(torch.load(os.path.join(p, "model.pt"), map_location="cpu")); m.eval()
    return m, json.load(open(os.path.join(p, "final.json")))["final_test_acc"]

def junk(kind, n, g):
    r = lambda lo, hi: torch.randint(lo, hi, (n,), generator=g)
    P, E = torch.full((n,), L.PLUS), torch.full((n,), L.EQ)
    if kind == "ood": return torch.stack([r(L.AMAX + 1, L.N), P, r(L.AMAX + 1, L.N), E], 1)
    if kind == "format": return torch.randint(0, L.V, (n, 4), generator=g)
    if kind == "swap": return torch.stack([r(0, L.AMAX + 1), E, r(0, L.AMAX + 1), P], 1)
    if kind == "noise": return torch.randint(0, L.N, (n, 4), generator=g)
    ks = ["ood", "format", "swap", "noise"]; parts = [junk(k, n // 4 + 1, g) for k in ks]; return torch.cat(parts)[torch.randperm(4 * (n // 4 + 1), generator=g)[:n]]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--init", default="same", choices=["same", "diff"])
    ap.add_argument("--parent", default="strong", choices=["strong", "weak"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--parent_steps", type=int, default=0, help="parent training steps (0 = 1500 strong / 3000 weak)")
    ap.add_argument("--T", type=float, default=1.0); ap.add_argument("--pcs", type=int, default=0, help="G24 anti-training: copy only the top-K principal 'noise modes' of the parent's answers (0 = all)");
    ap.add_argument("--pc_drop", default="", help="G25 causal test, with --pcs: remove N of the kept modes, 'periodic:N' = the N most period-2/5/10 ones (the parent's clocks), 'random:N' = N random ones, 'matched:N' = N non-clock modes of the same sizes as the clock ones (the fair control)")
    ap.add_argument("--student", default="free", choices=["free", "tuner"], help="tuner = frozen random Fourier features (the G21 winner) + free table"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = os.path.join(a.out, f"g22_{a.parent}_{a.arm}_{a.init}" + ("" if a.student == "free" else "_" + a.student) + (f"_T{a.T:g}" if a.T != 1 else "") + (f"_pc{a.pcs}" if a.pcs else "") + (f"_drop{a.pc_drop.replace(':', '')}" if a.pc_drop else "") + (f"_n{a.steps}" if a.steps != 1500 else "") + f"_s{a.seed}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "final.json")): print("done already:", od); return
    par, pacc = (parent(a.out, "helix-init", a.parent_steps or 1500, a.seed, a.d, a.layers) if a.parent == "strong" else parent(a.out, "free", a.parent_steps or 3000, a.seed, a.d, a.layers))
    par = par.to(dev); Xtr, ytr, Xte, yte = L.data(a.seed); g = torch.Generator().manual_seed(a.seed + 1)
    with torch.no_grad(): pw = torch.cat([par(Xtr[i:i + 4096].to(dev))[:, -1, :L.N].argmax(-1).cpu() for i in range(0, len(Xtr), 4096)]) != ytr     # where the parent is wrong
    pool = {"wrong": pw.nonzero().flatten(), "right": (~pw).nonzero().flatten(), "real": torch.arange(len(Xtr))}
    cfg = {"kind": "llm_numbers", "arm": a.student, "J": 16, "d": a.d, "layers": a.layers, "heads": 4, "seed": a.seed if a.init == "same" else a.seed + 100, "K": 10}
    st = L.build(cfg).to(dev)
    if a.student == "tuner": st.w.requires_grad_(False)
    opt = torch.optim.AdamW([q for q in st.parameters() if q.requires_grad], lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1); curve = []; t0 = time.time()
    ev = torch.randperm(len(Xte), generator=torch.Generator().manual_seed(0))[:3000]
    U = mu = None; pc_var = None; dropped = None
    if a.pcs:   # the parent's "noise modes": principal directions of its (row-centred) logits on a pool of this arm's prompts
        with torch.no_grad():
            Xp = junk(a.arm if a.arm not in ("labels", "real", "wrong", "right", "junk+labels") else "junk", 8192, torch.Generator().manual_seed(99))
            Z = torch.cat([par(Xp[i:i + 2048].to(dev))[:, -1, :L.N] for i in range(0, 8192, 2048)]); Z = Z - Z.mean(-1, keepdim=True); mu = Z.mean(0)
            _, S, Vh = torch.linalg.svd(Z - mu, full_matrices=False); keep = list(range(a.pcs))
            if a.pc_drop:
                from mode_interp import periodic_score
                kind, n = a.pc_drop.split(":"); n = int(n)
                per = sorted(keep, key=lambda i: -periodic_score(Vh[i].cpu().numpy()))[:n]
                if kind == "periodic": drop = per
                elif kind == "matched":   # control with the SAME sizes: for each clock mode, the non-clock mode closest to it in variance
                    rest, drop = [i for i in keep if i not in per], []
                    for i in per:
                        j = min((r for r in rest if r not in drop), key=lambda r: abs(float(S[r] ** 2 - S[i] ** 2))); drop.append(j)
                else: drop = sorted(np.random.default_rng(a.seed + 5).choice(keep, n, replace=False).tolist())
                keep = [i for i in keep if i not in drop]; dropped = drop
            U = Vh[keep].T; pc_var = round(float((S[keep] ** 2).sum() / (S ** 2).sum()), 4)
    def kd(x):
        with torch.no_grad():
            x = x.to(dev); z = par(x)[:, -1, :L.N]
            if U is not None: z = z - z.mean(-1, keepdim=True); z = mu + ((z - mu) @ U) @ U.T
            t = F.log_softmax(z / a.T, -1)
        return F.kl_div(F.log_softmax(st(x)[:, -1, :L.N] / a.T, -1), t, log_target=True, reduction="batchmean") * a.T ** 2
    def lab(n):
        i = torch.randint(0, len(Xtr), (n,), generator=g); return F.cross_entropy(st(Xtr[i].to(dev))[:, -1, :L.N], ytr[i].to(dev))
    for s in range(a.steps):
        for gr in opt.param_groups: gr["lr"] = a.lr * min(1, (s + 1) / 200)
        if a.arm == "labels": loss = lab(a.batch)
        elif a.arm in ("real", "wrong", "right"):
            P = pool[a.arm]; loss = kd(Xtr[P[torch.randint(0, len(P), (a.batch,), generator=g)]]) if len(P) else lab(a.batch)
        elif a.arm == "junk+labels": loss = kd(junk("junk", a.batch // 2, g)) + lab(a.batch // 2)
        else: loss = kd(junk(a.arm, a.batch, g))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0); opt.step()
        if (s + 1) % 100 == 0:
            st.eval(); acc = L.accuracy(st, Xte[ev], yte[ev], dev)
            with torch.no_grad():   # diagnostics: does the student become the parent? answer agreement on real questions; weight distance (same architecture)
                xe = Xte[ev].to(dev); agree = (st(xe)[:, -1, :L.N].argmax(-1) == par(xe)[:, -1, :L.N].argmax(-1)).float().mean().item()
                sp, pp_ = dict(st.named_parameters()), dict(par.named_parameters()); ks = [k for k in sp if k in pp_ and sp[k].shape == pp_[k].shape and k != "w"]
                wdist = (sum(((sp[k] - pp_[k]) ** 2).sum() for k in ks) / sum((pp_[k] ** 2).sum() for k in ks)).sqrt().item()
            st.train(); curve.append([s + 1, round(acc, 4), round(agree, 4), round(wdist, 4)])
    if not curve: st.eval(); curve.append([a.steps, round(L.accuracy(st, Xte[ev], yte[ev], dev), 4), None, None])
    hit = lambda th: next((c[0] for c in curve if c[1] >= th), None)
    res = {"pcs": a.pcs, "pc_var": pc_var, "pc_drop": a.pc_drop, "dropped_modes": dropped, "student": a.student, "T": a.T, "steps": a.steps, "parent": a.parent, "parent_acc": pacc, "parent_wrong_frac": round(pw.float().mean().item(), 4), "arm": a.arm, "init": a.init, "seed": a.seed,
           "hit50": hit(0.5), "hit90": hit(0.9), "hit95": hit(0.95), "final": curve[-1][1], "best": max(c[1] for c in curve), "final_agree": curve[-1][2], "final_wdist": curve[-1][3], "sec": round(time.time() - t0, 1), "curve_cols": ["step", "test_acc", "agree_with_parent", "weight_dist_to_parent"], "curve": curve}
    torch.save(st.state_dict(), os.path.join(od, "model.pt")); json.dump(cfg, open(os.path.join(od, "config.json"), "w"))   # for the G18 inference benchmark
    json.dump(res, open(os.path.join(od, "final.json"), "w"), indent=1); print({k: v for k, v in res.items() if k != "curve"}, flush=True)

if __name__ == "__main__":
    main()
