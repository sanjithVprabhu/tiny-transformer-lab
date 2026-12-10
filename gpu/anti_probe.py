"""G24 anti-training probe: what is the SHAPE of a trained model's wrongness, and does that shape predict transfer?

For a trained parent (the G22 number model, the G23 English byte model) and each kind of prompt (real ones and every
junk kind) this measures the parent's answers:
  entropy        mean bits of uncertainty per answer
  conf           mean probability of its top answer
  eff_dim        participation ratio of the (row-centred) logit covariance = how many directions the answers really use
                 (a "plane" of wrongness has a small eff_dim)
  top4 / top16   share of the answers' variance in their 4 / 16 strongest principal directions ("noise modes")
  coverage       share of the vocabulary that appears in the prompts (how much of the input space the prompts touch)
and lines these up with how well a student learned from that prompt kind (G22 accuracy / G23 bits per byte),
reporting Spearman rank correlations. Sanjith's hypothesis predicts: lower eff_dim -> better transfer.
The rival ("coverage") predicts: higher coverage -> better transfer.

  python anti_probe.py --g22 results --g23 results          -> results/G24_ANTI_PROBE.md + anti_probe.json
"""
import argparse, glob, json, math, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def shape(Z, X, V):
    Z = Z - Z.mean(-1, keepdim=True); P = F.softmax(Z, -1)
    ent = float((-(P * P.clamp_min(1e-12).log2()).sum(-1)).mean()); conf = float(P.max(-1).values.mean())
    C = Z - Z.mean(0); ev = torch.linalg.svdvals(C) ** 2; pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    return {"entropy": round(ent, 3), "conf": round(conf, 3), "eff_dim": round(pr, 2), "top4": round(float(ev[:4].sum() / ev.sum()), 3),
            "top16": round(float(ev[:16].sum() / ev.sum()), 3), "coverage": round(len(torch.unique(X)) / V, 3)}

def spearman(x, y):
    if len(x) < 3: return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); return round(float(np.corrcoef(rx, ry)[0, 1]), 3)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--g22", default="results"); ap.add_argument("--g23", default="results"); ap.add_argument("--data", default="data/prose")
    ap.add_argument("--out", default="results"); a = ap.parse_args(); R = {}; lines = ["# G24 anti-training probe: the shape of a trained model's wrongness\n"]
    import llm_numbers as L, absurd_distill as AD
    for pdir in sorted(glob.glob(os.path.join(a.g22, "parents_1500", "g17_helix-init_*"))):
        cfg = json.load(open(os.path.join(pdir, "config.json"))); m = L.build(cfg); m.load_state_dict(torch.load(os.path.join(pdir, "model.pt"), map_location="cpu")); m.eval()
        seed = cfg["seed"]; g = torch.Generator().manual_seed(5); Xtr = L.data(seed)[0]; rows = {}
        with torch.no_grad():
            for k in ("real", "ood", "format", "swap", "noise", "junk"):
                X = Xtr[torch.randint(0, len(Xtr), (4096,), generator=g)] if k == "real" else AD.junk(k, 4096, g)
                rows[k] = shape(m(X)[:, -1, :L.N], X, L.V)
        for k in rows:   # transfer: student accuracy from G22 (same init, T=1, free student), mean over seeds found
            f = glob.glob(os.path.join(a.g22, f"g22_strong_{k}_same_s*", "final.json")); rows[k]["transfer_acc"] = round(float(np.mean([json.load(open(x))["final"] for x in f])), 4) if f else None
        R[f"numbers_s{seed}"] = rows
    for pdir in sorted(glob.glob(os.path.join(a.g23, "g23_parent_*"))):
        if not os.path.exists(os.path.join(pdir, "model.pt")): continue
        import absurd_text as AT
        d = int(pdir.split("_d")[1].split("_")[0]); Lr = int(pdir.split("_L")[1].split("_")[0]); seed = int(pdir.rsplit("_s", 1)[1])
        sd = torch.load(os.path.join(pdir, "model.pt"), map_location="cpu"); ctx = sd["P"].shape[0]; H = 4 if d <= 256 else 6
        m = AT.GPT(d, Lr, H, ctx, seed); m.load_state_dict(sd); m.eval()
        tr = torch.from_numpy(np.fromfile(os.path.join(a.data, "train.bin"), dtype=np.uint8).astype(np.int64)); J = AT.Junk(tr, 7); rows = {}
        with torch.no_grad():
            for k in ("real", "bytes", "letters", "salad", "shuffle", "conlang", "junk"):
                X = AT.batch(tr, 64, ctx, torch.Generator().manual_seed(3))[0] if k == "real" else J.make(k, 64, ctx)
                rows[k] = shape(m(X).reshape(-1, 256), X, 256)
        for k in rows:
            f = glob.glob(os.path.join(a.g23, f"g23_{k}_same_d{d}_s{seed}", "final.json")); rows[k]["transfer_bpb"] = json.load(open(f[0]))["final_bpb"] if f else None
        R[f"text_d{d}_s{seed}"] = rows
    for name, rows in R.items():
        key = "transfer_acc" if name.startswith("numbers") else "transfer_bpb"; sign = 1 if key == "transfer_acc" else -1
        lines += [f"## {name}  (transfer = {'student accuracy, higher better' if sign > 0 else 'student bits/byte on real text, lower better'})\n",
                  "| prompts | entropy | conf | eff_dim | top4 | top16 | coverage | transfer |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {k} | {v['entropy']} | {v['conf']} | {v['eff_dim']} | {v['top4']} | {v['top16']} | {v['coverage']} | {v[key]} |" for k, v in rows.items()]
        J_ = [k for k, v in rows.items() if k != "real" and v[key] is not None]
        if len(J_) >= 3:
            t = [sign * rows[k][key] for k in J_]
            cor = {m_: spearman([rows[k][m_] for k in J_], t) for m_ in ("eff_dim", "top4", "entropy", "coverage")}
            rows["_spearman_vs_transfer"] = cor
            lines += ["", f"Spearman rank correlation with transfer quality, junk kinds only (n={len(J_)}): " + ", ".join(f"{k} {v}" for k, v in cor.items()),
                      "Hypothesis (small plane of wrongness) predicts eff_dim < 0 and top4 > 0; the coverage rival predicts coverage > 0.", ""]
    os.makedirs(a.out, exist_ok=True); json.dump(R, open(os.path.join(a.out, "anti_probe.json"), "w"), indent=1)
    open(os.path.join(a.out, "G24_ANTI_PROBE.md"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

if __name__ == "__main__":
    main()
