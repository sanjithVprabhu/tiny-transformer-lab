"""Adaptive collapse: let a group of embeddings reveal which waves it uses, then drop the waves it does not, one by one.

Every `check` steps after `warmup`, write the group's embeddings E (n tokens x d) in an orthonormal wave basis B
(columns = waves along the token order) and measure each frequency's power.
  keep  = the smallest set of frequencies holding `cover` of the power
        + every frequency whose power grew by `grow` or more since `patience` checks ago (a wave still forming)
  a frequency outside `keep` at `patience` checks in a row is dropped for good.
After every optimiser step the embeddings are projected back onto the surviving waves, so training continues inside
the band the model itself chose. Nothing about the right shape is given in advance.

score="amp"   rank waves by how much of the embedding they already hold (occupation).
score="grad"  rank waves by how hard the loss is pulling on them (power of the gradient in the same basis, summed
              since the last check): the transition-rate reading of Fermi's golden rule, rate ~ |<k| dL/dE>|^2.
              A wave that is still small but strongly driven is kept, so slow-to-grow fast waves are not starved.
score="both"  keep a wave if either test keeps it.

EigenBand is the same idea with no fixed basis: the waves are the eigenvectors of the table's own density matrix
rho = E E^T (its principal directions), and the kept rank only shrinks.
"""
import torch

class AdaptiveBand:
    def __init__(s, B, freq, warmup=200, check=100, cover=0.9, grow=1.2, patience=3, score="amp", min_alive=0):
        s.B = B / B.norm(dim=0, keepdim=True)                 # orthonormal columns (n x n)
        s.freq = freq.long(); s.nf = int(s.freq.max()) + 1
        s.alive = torch.ones(s.nf, dtype=torch.bool, device=B.device); s.alive[0] = True
        s.out = torch.zeros(s.nf, dtype=torch.long, device=B.device); s.hist = []
        s.warmup, s.check, s.cover, s.grow, s.patience = warmup, check, cover, grow, patience; s.log = []
        s.score = score; s.min_alive = min_alive; s.gacc = torch.zeros(s.nf, device=B.device)
    @torch.no_grad()
    def observe(s, G):
        """Call every step with the gradient of the same embeddings (only used by score grad/both)."""
        if s.score != "amp" and G is not None: s.gacc += s.power(G)
    @staticmethod
    def cover_set(P, cover):
        order = torch.argsort(P[1:], descending=True) + 1; cum = torch.cumsum(P[order], 0) / P[1:].sum().clamp_min(1e-12)
        keep = torch.zeros(P.shape, dtype=torch.bool, device=P.device); keep[0] = True; keep[order[: int((cum < cover).sum()) + 1]] = True
        return keep
    @torch.no_grad()
    def power(s, E):
        c = s.B.T @ E; P = torch.zeros(s.nf, device=E.device); P.index_add_(0, s.freq, (c ** 2).sum(1)); return P
    @torch.no_grad()
    def step(s, E, t):
        """Call once per training step with the current embeddings and step number; returns True if it pruned."""
        if t < s.warmup or t % s.check: return False
        P = s.power(E) * s.alive; s.hist.append(P.clone())
        keepA = s.cover_set(P, s.cover); keepG = s.cover_set(s.gacc * s.alive, s.cover); s.gacc.zero_()
        keep = keepA if s.score == "amp" else keepG if s.score == "grad" else keepA | keepG
        if len(s.hist) > s.patience: keep |= (P > s.grow * s.hist[-1 - s.patience]) & s.alive
        s.out = torch.where(keep | ~s.alive, torch.zeros_like(s.out), s.out + 1)
        drop = (s.out >= s.patience) & s.alive
        if s.min_alive and int((s.alive & ~drop)[1:].sum()) < s.min_alive:      # keep the strongest of the would-be-dropped to stay at the floor
            room = s.min_alive - int((s.alive & ~drop)[1:].sum()); cand = torch.nonzero(drop).flatten(); cand = cand[cand > 0]
            save = cand[torch.argsort(P[cand], descending=True)[:room]]; drop[save] = False; s.out[save] = 0
        s.alive &= ~drop
        s.log.append([int(t), int(s.alive[1:].sum())]); return bool(drop.any())
    @torch.no_grad()
    def project(s, E):
        """Keep only the surviving waves (in place)."""
        if bool(s.alive.all()): return
        m = s.alive[s.freq].float()[:, None]; E.copy_(s.B @ (m * (s.B.T @ E)))
    def kept(s): return [int(k) for k in torch.nonzero(s.alive).flatten() if k > 0]


class EigenBand:
    """Adaptive rank collapse in the table's own eigenbasis (no wave shape assumed).
    rho = E E^T has eigenvalues s_i^2 (the 'occupation' of each principal direction). Every `check` steps the
    smallest rank r holding `cover` of the occupation is measured; if it stays below the current rank for `patience`
    checks the rank drops to the largest of those r. After each step E is projected onto its top `rank` directions."""
    def __init__(s, n, d, warmup=200, check=100, cover=0.9, patience=3):
        s.rank = min(n, d); s.warmup, s.check, s.cover, s.patience = warmup, check, cover, patience; s.below = []; s.log = []
    @torch.no_grad()
    def step(s, E, t):
        if t < s.warmup or t % s.check: return False
        S2 = torch.linalg.svdvals(E.float()) ** 2; cum = torch.cumsum(S2, 0) / S2.sum().clamp_min(1e-12)
        r = int((cum < s.cover).sum()) + 1; s.below = (s.below + [r])[-s.patience:] if r < s.rank else []
        cut = len(s.below) >= s.patience
        if cut: s.rank = max(s.below); s.below = []
        s.log.append([int(t), s.rank]); return cut
    @torch.no_grad()
    def project(s, E):
        if s.rank >= min(E.shape): return
        U, S, Vh = torch.linalg.svd(E.float(), full_matrices=False); E.copy_((U[:, :s.rank] * S[:s.rank]) @ Vh[:s.rank])
    def kept(s): return [s.rank]
