"""Relate changes in sketch coordinates to changes in gallery order on past batches."""
import torch
from torch.nn.functional import normalize, cosine_similarity
from src.redraw_rank import changes


class ScoreMap:
    def __init__(self, basis, mode, stride=32, decay=.98):
        if stride < 1 or not 0 <= decay < 1:
            raise ValueError('Invalid update rule')
        self.basis = basis.detach()
        n = len(basis)
        self.matrix = torch.eye(n, device=basis.device)
        self.cross = torch.zeros_like(self.matrix)
        self.stride, self.decay, self.step = stride, decay, 0
        self.mode = mode
        if mode == 'permute':
            rng = torch.Generator().manual_seed(163)
            self.matrix = self.matrix[torch.randperm(n, generator=rng)]
        elif mode == 'reverse':
            self.matrix = self.matrix.roll(-1, 0)
        elif mode not in ('fit','transpose','placebo','polar_negative'):
            raise ValueError(mode)

    @torch.no_grad()
    def observe(self, d, g, target):
        if self.mode in ('permute','reverse'):
            return
        # A common orthogonal change of coordinates rotates the moment by conjugation.
        r = normalize(target)
        if self.mode == 'placebo':
            r = r.roll(1, 1)
        delta = normalize(d).T @ r @ normalize(g)
        self.cross.lerp_(delta,1-self.decay)
        self.step += 1
        if self.step % self.stride == 0:
            u, _, vt = torch.linalg.svd(self.cross, full_matrices=False)
            q = u @ vt
            if self.mode == 'transpose':
                q = q.T
            if self.mode == 'polar_negative':
                q = -q
            self.matrix = q

    def __call__(self, a,b,g,ta,tb,tg,ratio):
        d = (normalize(a.float())-normalize(b.float())) @ self.basis.T
        h = normalize(g.float()) @ self.basis.T
        h = h - h.mean(0,keepdim=True)
        target = changes(ta.detach(),tb.detach(),tg.detach())
        valid = target.norm(dim=-1) > 1e-6
        def loss(x,y):
            scores = (x @ self.matrix) @ y.T
            error = 1 - cosine_similarity(scores,target,dim=1,eps=1e-6)
            return (error*valid).sum()/valid.sum().clamp_min(1)
        out = loss(d,h.detach()) + ratio*loss(d.detach(),h)
        self.observe(d,h,target)
        return out
