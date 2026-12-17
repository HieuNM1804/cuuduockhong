"""Control the first-order retrieval effect of language KD at unit features."""
import torch
from torch.nn.functional import normalize


def project(x, anchors, g, residual, mode, common):
    # Minimal-norm right inverse for rows of anchors, regularized for repeats.
    gram = anchors @ anchors.T
    gram.diagonal().add_(2e-6)
    dual, _ = torch.linalg.solve_ex(gram, anchors)
    a = x - (x @ anchors.T) @ dual
    # With ridge regularization a is not an orthogonal projection.
    length = (x*a).sum(1, keepdim=True).clamp_min(1e-7)
    def tangent(z):
        return z - ((z * x).sum(1, keepdim=True) / length) * a
    free = tangent(g - (g @ anchors.T) @ dual)
    if mode == 'free':
        return free
    lift = tangent(residual @ dual)
    axes = (0, 1) if common else (1,)
    dot = (g * lift).sum(axes, keepdim=True)
    scale = dot / lift.square().sum(axes, keepdim=True).clamp_min(1e-10)
    if mode == 'forward':
        scale = scale.clamp_min(0.)
    elif mode != 'line':
        raise ValueError(mode)
    return free + scale * lift


def route(s, p, t, u, gs, gp, mode):
    delta = s @ p.T - t @ u.T
    delta = delta - delta.mean(1, keepdim=True)
    return (project(s, p, gs, delta, mode, False),
            project(p, s, gp, delta.T, mode, True))


class _Language(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, p, t, u, mode, strength):
        ctx.save_for_backward(s, p, t, u)
        ctx.mode, ctx.strength = mode, strength
        return s, p

    @staticmethod
    def backward(ctx, gs, gp):
        a, b = route(*ctx.saved_tensors, gs, gp, ctx.mode)
        return gs.lerp(a, ctx.strength), gp.lerp(b, ctx.strength), None, None, None, None


def language_branch(features, cfg):
    p, s, u, t = features[:4]
    s, p, t, u = [normalize(z.float(), dim=-1) for z in (s, p, t.detach(), u.detach())]
    s, p = _Language.apply(s, p, t, u, cfg['path_kd'], cfg.get('path_strength', 1.))
    return (p, s, *features[2:])
