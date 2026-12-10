"""G16: geometry of real language models' token embeddings (no training; needs the models from Hugging Face).

Questions, each against 200 shuffled orders (embed_geometry.measures):
  - Do all token embeddings sit on a sphere (spread of distances from the centre)? Do frequent tokens sit nearer the centre?
  - Numbers that are single tokens (0, 1, ... in order): a line (line fit) plus circles of period T = 2, 5, 10, 100
    (period-T fit = share of the distance pattern explained by (i - j) mod T) - the published "helix"?
  - Days of the week and months of the year: rings (ring fit, their natural cycle)?
  - Letters a-z, digits 0-9: in order (line / ring fit), or not?
  - Pythia checkpoints (same model at several training steps): WHEN do the rings and the helix form?
Models (default list; any Hugging Face causal LM name works with --models):
  gpt2, gpt2-medium, EleutherAI/pythia-160m (+ checkpoints step1000, step8000, step32000, step143000), Qwen/Qwen2.5-0.5B
Output: results/g16_llm_geometry.json and results/G16_LLM_GEOMETRY.md
Also: python llm_geometry.py --npy results/g17_*/num_emb.npy   analyses G17's own number embeddings the same way.
"""
import argparse, glob, json, os
import numpy as np
from embed_geometry import measures, lag_r2

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

def period_fits(E, rng, periods=(2, 5, 10, 100), nperm=100):
    E = np.asarray(E, dtype=np.float64); n = len(E); D = np.linalg.norm(E[:, None] - E[None], axis=-1); i = np.arange(n); out = {}
    for T in [p for p in periods if p < n]:
        lag = ((i[None] - i[:, None]) % T); lag = np.minimum(lag, T - lag); v = lag_r2(D, lag)
        null = [lag_r2(D[np.ix_(pi, pi)], lag) for pi in (rng.permutation(n) for _ in range(nperm))]
        out[f"period{T}"] = round(float(v), 3); out[f"period{T}_z"] = round(float((v - np.mean(null)) / (np.std(null) + 1e-12)), 1)
    P = (np.abs(np.fft.rfft(E - E.mean(0), axis=0)) ** 2).sum(1); P[0] = 0; top = np.argsort(P)[::-1][:6]
    out["strongest_periods"] = [round(n / k, 1) for k in top if k > 0]; return out

def single_token_ids(tok, words):
    ids = []
    for w in words:
        e = tok.encode(w, add_special_tokens=False)
        if len(e) != 1: return None
        ids.append(e[0])
    return ids

def analyse(E, tok, rng, freq_proxy=True):
    E = np.asarray(E, dtype=np.float64); res = {}; C = E - E.mean(0); r = np.linalg.norm(C, axis=1)
    res["all_tokens_norm_cv"] = round(float(r.std() / r.mean()), 3)
    if freq_proxy:   # BPE ids are assigned roughly in merge order, earlier = more frequent: a rough frequency proxy
        res["norm_vs_token_id_rank_corr"] = round(float(np.corrcoef(np.argsort(np.argsort(r)), np.arange(len(r)))[0, 1]), 3)
    for prefix, label in (("", "no space"), (" ", "leading space")):
        n = 0
        while n < 1000 and single_token_ids(tok, [prefix + str(n)]) is not None: n += 1
        if n >= 20:
            ids = single_token_ids(tok, [prefix + str(k) for k in range(n)]); m = measures(E[ids], rng, nperm=100)
            res[f"numbers 0-{n - 1} ({label})"] = {"line_fit": m["line_r2"], "line_z": m["line_r2_z"], "norm_cv": m["norm_cv"], "dims_used": m["pr"], **period_fits(E[ids], rng)}
    for name, words, ring in (("days", DAYS, True), ("months", MONTHS, True), ("letters a-z", [chr(c) for c in range(97, 123)], False), ("digits 0-9", [str(k) for k in range(10)], False)):
        for prefix in (" ", ""):
            ids = single_token_ids(tok, [prefix + w for w in words])
            if ids is not None:
                m = measures(E[ids], rng, nperm=200); res[f"{name} ('{prefix}')"] = {"ring_fit": m["ring_r2"], "ring_z": m["ring_r2_z"], "line_fit": m["line_r2"], "line_z": m["line_r2_z"], "norm_cv": m["norm_cv"]}; break
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="gpt2,gpt2-medium,EleutherAI/pythia-160m,Qwen/Qwen2.5-0.5B")
    ap.add_argument("--pythia_steps", default="step1000,step8000,step32000,step143000"); ap.add_argument("--npy", nargs="*", default=None); ap.add_argument("--out", default="results")
    a = ap.parse_args(); rng = np.random.default_rng(0); os.makedirs(a.out, exist_ok=True); results = {}; md = ["# G16: token-embedding geometry", ""]
    if a.npy:
        for f in a.npy:
            E = np.load(f); m = measures(E, rng, nperm=100); results[f] = {"line_fit": m["line_r2"], "line_z": m["line_r2_z"], "norm_cv": m["norm_cv"], "dims_used": m["pr"], **period_fits(E, rng)}
            md.append(f"- {f}: {results[f]}")
    else:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        jobs = []
        for m in a.models.split(","):
            jobs.append((m, None))
            if "pythia" in m: jobs += [(m, s) for s in a.pythia_steps.split(",")]
        for m, rev in jobs:
            key = m + (f"@{rev}" if rev else "")
            try:
                tok = AutoTokenizer.from_pretrained(m, revision=rev) if rev else AutoTokenizer.from_pretrained(m)
                model = AutoModelForCausalLM.from_pretrained(m, revision=rev) if rev else AutoModelForCausalLM.from_pretrained(m)
            except Exception as e:
                print("could not load", key, e); results[key] = {"error": str(e)[:200]}; continue
            Ein = model.get_input_embeddings().weight.detach().float().cpu().numpy(); res = {"input": analyse(Ein, tok, rng)}
            Eout = model.get_output_embeddings().weight.detach().float().cpu().numpy() if model.get_output_embeddings() is not None else None
            if Eout is not None and not np.shares_memory(Eout, Ein) and not np.allclose(Eout[:100], Ein[:100]): res["output"] = analyse(Eout, tok, rng, freq_proxy=False)
            results[key] = res; print(key, json.dumps(res)[:600], flush=True)
            md += [f"## {key}", "", "```", json.dumps(res, indent=1), "```", ""]; del model
    json.dump(results, open(os.path.join(a.out, "g16_llm_geometry.json"), "w"), indent=1); open(os.path.join(a.out, "G16_LLM_GEOMETRY.md"), "w").write("\n".join(md))

if __name__ == "__main__":
    main()
