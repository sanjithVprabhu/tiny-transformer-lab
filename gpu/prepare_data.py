"""Build the five data domains as byte arrays (vocab = 256 bytes, no tokenizer needed).

    python prepare_data.py                 # download real data from Hugging Face (needs `pip install datasets`)
    python prepare_data.py --local         # no download: Python docs (prose) + Python stdlib (code) + generated maths

Writes data/<domain>/train.bin and data/<domain>/val.bin (uint8). Domains:
    prose   English text          (default: wikitext-103)
    code    Python source         (default: codeparrot-clean-valid)
    maths   word problems + generated arithmetic (default: gsm8k + generated)
    noise   random bytes           (unlearnable)            -- generated on the fly by mix_text.py, nothing written
    repeat  one paragraph repeated (learnable, then useless)
Each real domain is capped at --cap_mb megabytes.
"""
import argparse, os, random
import numpy as np

def save(domain, text, val_frac=0.02):
    b = np.frombuffer(text.encode("utf-8", errors="ignore"), dtype=np.uint8)
    n = int(len(b) * (1 - val_frac)); os.makedirs(f"data/{domain}", exist_ok=True)
    b[:n].tofile(f"data/{domain}/train.bin"); b[n:].tofile(f"data/{domain}/val.bin")
    print(f"{domain:7s} {len(b)/1e6:8.1f} MB  (train {n/1e6:.1f} MB, val {(len(b)-n)/1e6:.2f} MB)")

def gen_maths(n, seed=0):
    r = random.Random(seed); out = []
    for _ in range(n):
        a, b = r.randint(1, 999), r.randint(1, 999); op = r.choice("+-*")
        out.append(f"{a}{op}{b}={a + b if op == '+' else a - b if op == '-' else a * b}")
    return "; ".join(out)

def take(it, field, cap):
    parts, size = [], 0
    for row in it:
        t = row[field] if isinstance(field, str) else field(row)
        if not t: continue
        parts.append(t); size += len(t)
        if size >= cap: break
    return "\n".join(parts)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--local", action="store_true"); ap.add_argument("--cap_mb", type=float, default=40)
    a = ap.parse_args(); cap = int(a.cap_mb * 1e6)
    if a.local:
        import glob, sysconfig, pydoc_data.topics as T
        prose = "\n".join(T.topics.values())
        code = "".join(open(f, encoding="utf-8", errors="ignore").read() for f in sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/**/*.py", recursive=True)))[:cap]
        maths = gen_maths(cap // 14)
    else:
        from datasets import load_dataset
        prose = take(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True), "text", cap)
        code = take(load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True), "content", cap)
        gsm = take(load_dataset("openai/gsm8k", "main", split="train"), lambda r: r["question"] + "\n" + r["answer"], cap // 2)
        maths = gsm + "\n" + gen_maths((cap - len(gsm)) // 14)
    save("prose", prose); save("code", code); save("maths", maths)
    para = prose[20000:20400]; save("repeat", (para + "\n") * max(1, (5_000_000 // (len(para) + 1))))
    print("noise   generated on the fly (uniform random bytes)")

if __name__ == "__main__":
    main()
