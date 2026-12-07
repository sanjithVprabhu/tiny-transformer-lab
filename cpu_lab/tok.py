"""
Byte-pair-encoding tokenizer with digit splitting.

* Every digit is always its own token (the same rule Llama-style tokenizers use),
  so merges never glue digits together.
* Runs of non-digit characters are "chunks"; BPE merges happen only inside chunks.
* Special tokens: <pad>=0, <bos>=1, <eos>=2.
"""

from collections import Counter

SPECIALS = ["<pad>", "<bos>", "<eos>"]
PAD, BOS, EOS = 0, 1, 2


def chunks(text):
    """Pre-tokenization: each digit alone, maximal runs of other characters together."""
    out, cur = [], ""
    for ch in text:
        if ch.isdigit():
            if cur:
                out.append(cur); cur = ""
            out.append(ch)
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


class Tokenizer:
    def __init__(self, base_chars, merges):
        self.base = list(base_chars)
        self.merges = [tuple(m) for m in merges]          # ordered list of (a, b)
        self.vocab = SPECIALS + self.base + [a + b for a, b in self.merges]
        self.id = {t: i for i, t in enumerate(self.vocab)}

    @classmethod
    def train(cls, texts, n_merges):
        base = sorted({ch for t in texts for ch in t})
        words = Counter()
        for t in texts:
            for c in chunks(t):
                if not c.isdigit():
                    words[tuple(c)] += 1
        merges = []
        for _ in range(n_merges):
            pairs = Counter()
            for w, n in words.items():
                for a, b in zip(w, w[1:]):
                    pairs[(a, b)] += n
            if not pairs:
                break
            # most frequent pair; ties broken by sorted order so results are reproducible
            top = max(pairs.values())
            best = sorted(p for p, n in pairs.items() if n == top)[0]
            merges.append(best)
            new_words = Counter()
            for w, n in words.items():
                new_words[cls._apply(w, best)] += n
            words = new_words
        return cls(base, merges)

    @staticmethod
    def _apply(w, pair):
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and (w[i], w[i + 1]) == pair:
                out.append(w[i] + w[i + 1]); i += 2
            else:
                out.append(w[i]); i += 1
        return tuple(out)

    def encode_chunk(self, c):
        if c.isdigit():
            return [c]
        w = tuple(c)
        for m in self.merges:
            w = self._apply(w, m)
        return list(w)

    def encode(self, text, bos=False, eos=False):
        ids = [BOS] if bos else []
        for c in chunks(text):
            ids += [self.id[t] for t in self.encode_chunk(c)]
        if eos:
            ids.append(EOS)
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if i > 2)

    def to_dict(self):
        return {"base": self.base, "merges": [list(m) for m in self.merges], "vocab": self.vocab}
