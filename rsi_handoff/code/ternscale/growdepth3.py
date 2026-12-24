"""Final combination round for the growing-depth network (approved 2026-12-21: "yes run the final combination round then
plan B"). Combines the winners of growdepth2 and gives every key arm 3 seeds. Same model, data, steps and metrics;
results go into results_grow2\\ next to the earlier arms, so growdepth2.py --summary shows everything together.
  grow-r10-isq-slow      the growdepth2 winner (seeds 0, 1 exist; adds seed 2)
  grow-r20-isq-slow      winner with 20% replay (to compare with the normal network at 20%, the best non-joint mean)
  grow-r10-isq-slow-inter / grow-r20-isq-slow-inter   + new blocks spread through the stack
  grow-r10-isq-slow-float / grow-r10-isq-slow-inter-float   float twins: is the ternary advantage still there?
  seq-r20                normal network, 20% replay (seeds 0, 1 exist; adds seed 2)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import growdepth2 as G2
W = dict(isq=True, old_lr=0.1)
G2.ARMS = {
    "grow-r10-isq-slow": dict(W), "grow-r20-isq-slow": dict(W, replay=0.2),
    "grow-r10-isq-slow-inter": dict(W, place="inter"), "grow-r20-isq-slow-inter": dict(W, replay=0.2, place="inter"),
    "grow-r10-isq-slow-float": dict(W, tern=False), "grow-r10-isq-slow-inter-float": dict(W, tern=False, place="inter"),
    "seq-r20": dict(mode="seq", replay=0.2),
}
G2.SEEDS = {a: (0, 1, 2) for a in G2.ARMS} | {"grow-r10-isq-slow": (2,), "seq-r20": (2,)}

if __name__ == "__main__":
    if "--smoke" in sys.argv:
        G2.OUT = os.path.join(HERE, "smoke_grow3")
    G2.main()
