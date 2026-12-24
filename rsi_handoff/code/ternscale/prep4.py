"""Data for the growing-depth scale test (growdepth4.py): 5 extra subjects, byte level, written as uint8 train.bin / val.bin
in C:\\ttl\\addons\\ternscale\\data4\\<subject>. Downloads go to the C:\\ttl Hugging Face cache (HF_HOME) only.
Run only after the user approved these downloads in chat.
  stories   roneneldan/TinyStories        TinyStories-valid.txt                         19.4 MB  CDLA-Sharing-1.0
  science   CShorten/ML-ArXiv-Papers      ML-Arxiv-Papers.csv (titles + abstracts)     147.0 MB  AFL-3.0
  medicine  qiaojin/PubMedQA              pqa_unlabeled/train-00000-of-00001.parquet    66.0 MB  MIT
  law       coastalcph/lex_glue           ledgar/train-00000-of-00001.parquet           20.9 MB  CC-BY-4.0
  dialogue  allenai/soda                  valid.parquet                                 82.9 MB  CC-BY-4.0
Each subject is capped at 20 MB of training text and 0.6 MB of validation text (split by document, last 3% = validation).
"""
import os, sys
os.environ.setdefault("HF_HOME", r"C:\ttl\cache\huggingface")
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "data4")
TRAIN_CAP, VAL_CAP = 20_000_000, 600_000
FILES = {
    "stories": ("roneneldan/TinyStories", "TinyStories-valid.txt"),
    "science": ("CShorten/ML-ArXiv-Papers", "ML-Arxiv-Papers.csv"),
    "medicine": ("qiaojin/PubMedQA", "pqa_unlabeled/train-00000-of-00001.parquet"),
    "law": ("coastalcph/lex_glue", "ledgar/train-00000-of-00001.parquet"),
    "dialogue": ("allenai/soda", "valid.parquet"),
}

def docs(name, path):
    if name == "stories":
        return [d.strip() for d in open(path, encoding="utf-8", errors="replace").read().split("<|endoftext|>") if d.strip()]
    if name == "science":
        df = pd.read_csv(path); return [f"{t.strip()}\n{a.strip()}" for t, a in zip(df["title"].astype(str), df["abstract"].astype(str))]
    df = pd.read_parquet(path)
    if name == "medicine":
        out = []
        for q, c, a in zip(df["question"], df["context"], df["long_answer"]):
            ctx = " ".join(c["contexts"]) if isinstance(c, dict) else str(c)
            out.append(f"Question: {q}\n{ctx}\nAnswer: {a}")
        return out
    if name == "law":
        return [str(t).strip() for t in df["text"]]
    if name == "dialogue":
        out = []
        for narr, turns, spk in zip(df["narrative"], df["dialogue"], df["speakers"]):
            out.append(str(narr).strip() + "\n" + "\n".join(f"{s}: {t}" for s, t in zip(spk, turns)))
        return out
    raise KeyError(name)

def write(name, ds):
    rng = np.random.default_rng(0); idx = rng.permutation(len(ds)); nval = max(1, int(0.03 * len(ds)))
    parts = {"val": [ds[i] for i in idx[:nval]], "train": [ds[i] for i in idx[nval:]]}
    os.makedirs(os.path.join(OUT, name), exist_ok=True); sizes = {}
    for split, cap in (("train", TRAIN_CAP), ("val", VAL_CAP)):
        buf, n = [], 0
        for d in parts[split]:
            b = (d + "\n\n").encode("utf-8"); buf.append(b); n += len(b)
            if n >= cap: break
        data = b"".join(buf)[:cap]; open(os.path.join(OUT, name, f"{split}.bin"), "wb").write(data); sizes[split] = len(data)
    print(name, len(ds), "documents ->", sizes, flush=True)

if __name__ == "__main__":
    for name in (sys.argv[1:] or FILES):
        repo, fn = FILES[name]
        write(name, docs(name, hf_hub_download(repo, fn, repo_type="dataset")))
