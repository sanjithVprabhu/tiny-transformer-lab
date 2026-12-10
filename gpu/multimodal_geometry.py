"""G19: what shapes do trained models of other kinds hold? Pretrained vision, video, audio and multimodal models
(downloads only), plus G20's own trained models (--npy).

For every learned position table (parameter names with "position", "pos_embed", "time_embed", ...):
  line_fit     share of the distance pattern explained by |i - j| (positions laid out along a line)
  ring_fit     the same for circular distance (a ring)
  grid_fit     for a square table (or square + 1 CLS row): share explained by (|row_i - row_j|, |col_i - col_j|) (a 2-D grid)
  waves_top10  share of power in the 10 strongest cosine waves along the table (2-D for grids)
  norm_cv      spread of distances from the centre (0 = all on one sphere)
  each fit with z = distance above 100 shuffled orders
For token / class embedding tables: norm_cv (sphere?) and dimensions used.
For CLIP and CLAP: the modality gap: the angle between the mean image (or audio) embedding and the mean text embedding,
on a small generated set (a known effect: the two modalities sit in separate cones on the sphere).
Models (default; --models to change): google/vit-base-patch16-224, facebook/dinov2-small, openai/clip-vit-base-patch32,
facebook/timesformer-base-finetuned-k400, openai/whisper-tiny, laion/clap-htsat-unfused, gpt2 (the LLM baseline).
Output: results/G19_MULTIMODAL_GEOMETRY.md and results/g19_multimodal_geometry.json
"""
import argparse, glob, json, math, os, re
import numpy as np
from embed_geometry import lag_r2

def fits(E, rng, nperm=100):
    E = np.asarray(E, dtype=np.float64); n = len(E); D = np.linalg.norm(E[:, None] - E[None], axis=-1); i = np.arange(n)
    out = {}; C = E - E.mean(0); r = np.linalg.norm(C, axis=1); out["n"] = n; out["norm_cv"] = round(float(r.std() / (r.mean() + 1e-12)), 3)
    ev = np.linalg.eigvalsh(C.T @ C / n)[::-1]; ev = ev[ev > 1e-12]; out["dims_used"] = round(float(ev.sum() ** 2 / (ev ** 2).sum()), 1)
    lags = {"line_fit": np.abs(i[None] - i[:, None]), "ring_fit": np.minimum((i[None] - i[:, None]) % n, (i[:, None] - i[None]) % n)}
    g = int(round(math.sqrt(n)))
    if g * g == n and g >= 3:
        rr, cc = i // g, i % g; lags["grid_fit"] = np.abs(rr[None] - rr[:, None]) * g + np.abs(cc[None] - cc[:, None])
    for k, lag in lags.items():
        v = lag_r2(D, lag); null = [lag_r2(D[np.ix_(p, p)], lag) for p in (rng.permutation(n) for _ in range(nperm))]
        out[k] = round(float(v), 3); out[k + "_z"] = round(float((v - np.mean(null)) / (np.std(null) + 1e-12)), 1)
    def dctm(m):
        x = np.arange(m); B = np.cos(np.pi * (x[:, None] + 0.5) * x[None] / m); return B / np.linalg.norm(B, axis=0)
    B = np.kron(dctm(g), dctm(g)) if "grid_fit" in lags else dctm(n); P = ((B.T @ C) ** 2).sum(1); P[0] = 0
    out["waves_top10"] = round(float(np.sort(P)[::-1][:10].sum() / (P.sum() + 1e-12)), 3); return out

POS = re.compile(r"(position|pos_embed|time_embed|positional)", re.I)

def tables(model):
    out = {}
    for name, p in model.named_parameters():
        if p.dim() == 3 and p.shape[0] == 1: p = p[0]
        if p.dim() != 2 or p.shape[0] < 8: continue
        if POS.search(name):
            W = p.detach().float().cpu().numpy(); g = int(round(math.sqrt(len(W) - 1)))
            if g * g == len(W) - 1: W = W[1:]          # drop the CLS row of a ViT-style table
            out[name] = ("position", W)
    emb = [(n, p) for n, p in model.named_parameters() if p.dim() == 2 and ("embed_tokens" in n or "wte" in n or "word_embeddings" in n or "token_embedding" in n)]
    for n, p in emb[:2]: out[n] = ("tokens", p.detach().float().cpu().numpy())
    return out

def modality_gap(name):
    import torch
    rng = np.random.default_rng(0); imgs = (rng.random((32, 224, 224, 3)) * 255).astype(np.uint8)
    texts = [f"a photo of a {w}" for w in ["dog", "cat", "car", "tree", "house", "boat", "bird", "flower"] * 4]
    if "clip" in name:
        from transformers import CLIPModel, CLIPProcessor
        m, pr = CLIPModel.from_pretrained(name), CLIPProcessor.from_pretrained(name)
        with torch.no_grad(): a = m.get_image_features(**pr(images=list(imgs), return_tensors="pt")); b = m.get_text_features(**pr(text=texts, return_tensors="pt", padding=True))
    else:
        from transformers import ClapModel, ClapProcessor
        m, pr = ClapModel.from_pretrained(name), ClapProcessor.from_pretrained(name); aud = [rng.normal(0, 0.1, 48000).astype(np.float32) for _ in range(32)]
        with torch.no_grad(): a = m.get_audio_features(**pr(audios=aud, sampling_rate=48000, return_tensors="pt")); b = m.get_text_features(**pr(text=texts, return_tensors="pt", padding=True))
    a = torch.nn.functional.normalize(a, dim=-1).mean(0); b = torch.nn.functional.normalize(b, dim=-1).mean(0)
    return {"angle_between_modality_means_deg": round(float(torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(a, b, dim=0)))), 1),
            "gap_length": round(float((a - b).norm()), 3)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt2,google/vit-base-patch16-224,facebook/dinov2-small,openai/clip-vit-base-patch32,facebook/timesformer-base-finetuned-k400,openai/whisper-tiny,laion/clap-htsat-unfused")
    ap.add_argument("--npy", nargs="*", default=None, help="analyse saved tables instead, e.g. results/g20_*/pos_*.npy"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); rng = np.random.default_rng(0); os.makedirs(a.out, exist_ok=True); res = {}; md = ["# G19: geometry across model types", ""]
    if a.npy:
        for f in a.npy:
            E = np.load(f); res[f] = fits(E, rng); md.append(f"- {f}: {res[f]}")
    else:
        from transformers import AutoModel
        for name in a.models.split(","):
            try: model = AutoModel.from_pretrained(name)
            except Exception as e: print("could not load", name, e); res[name] = {"error": str(e)[:200]}; continue
            r = {}
            for t, (kind, W) in tables(model).items():
                if kind == "tokens": C = W - W.mean(0); nr = np.linalg.norm(C, axis=1); r[t] = {"kind": kind, "n": len(W), "norm_cv": round(float(nr.std() / nr.mean()), 3)}
                else: r[t] = {"kind": kind, **fits(W, rng)}
            if "clip" in name or "clap" in name:
                try: r["modality_gap"] = modality_gap(name)
                except Exception as e: r["modality_gap"] = {"error": str(e)[:200]}
            res[name] = r; print(name, json.dumps(r)[:700], flush=True); md += [f"## {name}", "", "```", json.dumps(r, indent=1), "```", ""]; del model
    json.dump(res, open(os.path.join(a.out, "g19_multimodal_geometry.json"), "w"), indent=1); open(os.path.join(a.out, "G19_MULTIMODAL_GEOMETRY.md"), "w").write("\n".join(md))

if __name__ == "__main__":
    main()
