"""
The task: two-digit addition with written-out reasoning.

Prompt:      47+38=
Reasoning:   7+8=15 carry 1 4+3+1=8 so 85

Pretraining text ("the internet"): plain facts like 7+8=15, 4+3+1=8 and 47+38=85.
SFT data: a small set of worked examples in the reasoning format.
RL: fresh problems; reward = 1 if the number after "so" is the right sum.
"""
import random


def reasoning(a, b):
    ua, ub, ta, tb = a % 10, b % 10, a // 10, b // 10
    us = ua + ub
    c = us // 10
    ts = ta + tb + c
    return f"{ua}+{ub}={us} carry {c} {ta}+{tb}+{c}={ts} so {a + b}"


def prompt(a, b):
    return f"{a}+{b}="


def split_pairs(seed=0, n_eval=400):
    pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    rnd = random.Random(seed)
    rnd.shuffle(pairs)
    return pairs[n_eval:], pairs[:n_eval]          # train pairs, held-out eval pairs


def pretrain_texts(train_pairs, n, seed=1):
    """Lines of 2-5 facts separated by spaces, like facts scattered through real text.
    Mostly single-digit facts; only a sprinkle of two-digit sums (from a small fixed set),
    so the model knows the building blocks but can't do two-digit addition in one jump.
    Putting several facts on a line teaches the model to use a fact anywhere in a sequence,
    not only right after <bos>."""
    rnd = random.Random(seed)

    def fact():
        r = rnd.random()
        if r < 0.47:
            x, y = rnd.randint(0, 9), rnd.randint(0, 9)
            return f"{x}+{y}={x + y}"
        if r < 0.94:
            x, y, c = rnd.randint(0, 9), rnd.randint(0, 9), rnd.randint(0, 1)
            return f"{x}+{y}+{c}={x + y + c}"
        a, b = rnd.choice(train_pairs[:150])
        return f"{a}+{b}={a + b}"

    return [" ".join(fact() for _ in range(rnd.randint(2, 5))) for _ in range(n)]


def parse_answer(text):
    """Number after the last 'so', or None if the trace is malformed."""
    if " so " not in text:
        return None
    tail = text.rsplit(" so ", 1)[1].strip()
    return int(tail) if tail.isdigit() else None
