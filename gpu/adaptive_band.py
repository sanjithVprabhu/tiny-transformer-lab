"""Adaptive collapse: let a group of embeddings reveal which waves it uses, then drop the waves it does not, one by one.

Every `check` steps after `warmup`, write the group's embeddings E (n tokens x d) in an orthonormal wave basis B
(columns = waves along the token order) and measure each frequency's power.
  keep  = the smallest set of frequencies holding `cover` of the power
        + every frequency whose power grew by `grow` or more since `patience` checks ago (a wave still forming)
  a frequency outside `keep` at `patience` checks in a row is dropped for good.
After every optimiser step the embeddings are projected back onto the surviving waves, so training continues inside
the band the model itself chose. Nothing about the right shape is given in advance.
"""
import torch

class AdaptiveBand:
    def __init__(s, B, freq, warmup=200, check=100, cover=0.9, grow=1.2, patience=3):
        s.B = B / B.norm(dim=0, keepdim=True)                 # orthonormal columns (n x n)
        s.freq = freq.long(); s.nf = int(s.freq.max()) + 1
        s.alive = torch.ones(s.nf, dtype=torch.bool, device=B.device); s.alive[0] = True
        s.out = torch.zeros(s.nf, dtype=torch.long, device=B.device); s.hist = []
        s.warmup, s.check, s.cover, s.grow, s.patience = warmup, check, cover, grow, patience; s.log = []
    @torch.no_grad()
    def power(s, E):
        c = s.B.T @ E; P = torch.zeros(s.nf, device=E.device); P.index_add_(0, s.freq, (c ** 2).sum(1)); return P
    @torch.no_grad()
    def step(s, E, t):
        """Call once per training step with the current embeddings and step number; returns True if it pruned."""
        if t < s.warmup or t % s.check: return False
        P = s.power(E) * s.alive; s.hist.append(P.clone())
        order = torch.argsort(P[1:], descending=True) + 1; cum = torch.cumsum(P[order], 0) / P[1:].sum().clamp_min(1e-12)
        keep = torch.zeros_like(s.alive); keep[0] = True; keep[order[: int((cum < s.cover).sum()) + 1]] = True
        if len(s.hist) > s.patience: keep |= (P > s.grow * s.hist[-1 - s.patience]) & s.alive
        s.out = torch.where(keep | ~s.alive, torch.zeros_like(s.out), s.out + 1)
        drop = (s.out >= s.patience) & s.alive; s.alive &= ~drop
        s.log.append([int(t), int(s.alive[1:].sum())]); return bool(drop.any())
    @torch.no_grad()
    def project(s, E):
        """Keep only the surviving waves (in place)."""
        if bool(s.alive.all()): return
        m = s.alive[s.freq].float()[:, None]; E.copy_(s.B @ (m * (s.B.T @ E)))
    def kept(s): return [int(k) for k in torch.nonzero(s.alive).flatten() if k > 0]
