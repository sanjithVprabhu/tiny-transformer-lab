"""Stage 1 side tests for the growing-depth network (approved 2026-12-21: "make sure all this is added ... thoroughly
testing everything in this direction ... before moving to plan B"). Same 3-subject setup as growdepth2/3 (d 256, sections
of 4, 1500 steps per subject); results go into results_grow2\\ so growdepth2.py --summary shows them next to every
earlier arm. 3 seeds each.

A. The "why" test. Ternary forgets less than float when old sections are frozen, more when they learn slowly. Maths:
   a ternary branch passes c_tern = rho^2/2 = 0.0965 of the signal power a float branch passes (c_fp = 0.5), i.e. amplitude
   sqrt(0.193) = 0.44. Test: a float network whose branches are scaled by 0.44 (push-matched). If it forgets like ternary,
   the smaller push is the mechanism; if it forgets like float, it is something else (e.g. discrete weight flips).
     grow-r10-isq-float          frozen old sections, float               (the missing float twin of grow-r10-isq)
     grow-r10-isq-push           frozen, float with push 0.44
     grow-r10-isq-slow-push      slow old sections, float with push 0.44
B. Depth scaling rule for repeated growth: 1/sqrt(2L) (ours) vs 1/(2L) vs none, with the winning recipe at 20% replay.
     grow-r20-slow               no depth scaling
     grow-r20-isL-slow           1/(2 Lmax)
C. Teacher distillation on replay (the old model's answers on old data, KL weight 1), for ours and for the standard method.
     grow-r20-isq-slow-kd        ours + distillation
     seq-r20-kd                  standard + distillation (a strong DER/LwF-style competitor)
D. Wave/helix digit embeddings (byte-level form of the main suite's fastest-training number embedding).
     grow-r20-isq-slow-wave
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import growdepth2 as G2
W = dict(isq=True, old_lr=0.1, replay=0.2)
G2.ARMS = {
    "grow-r10-isq-float": dict(isq=True, tern=False),
    "grow-r10-isq-push": dict(isq=True, tern=False, push=0.44),
    "grow-r10-isq-slow-push": dict(isq=True, old_lr=0.1, tern=False, push=0.44),
    "grow-r20-slow": dict(W, isq=False),
    "grow-r20-isL-slow": dict(W, isq="L"),
    "grow-r20-isq-slow-kd": dict(W, kd=1.0),
    "seq-r20-kd": dict(mode="seq", replay=0.2, kd=1.0),
    "grow-r20-isq-slow-wave": dict(W, wave=True),
}
G2.SEEDS = {a: (0, 1, 2) for a in G2.ARMS}

if __name__ == "__main__":
    if "--smoke" in sys.argv:
        G2.OUT = os.path.join(HERE, "smoke_grow5")
    G2.main()
