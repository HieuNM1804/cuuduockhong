"""Transfer the two mixed terms of sketch/photo similarity, using seen text only."""
import torch
from torch.nn.functional import normalize


@torch.no_grad()
def basis(text):
    # Retain exactly the directions identifiable from within-template log odds.
    t = normalize(text.detach().float(), dim=-1).double().cpu()
    _, s, v = torch.linalg.svd(t[1:] - t[:1], full_matrices=False)
    if not s.numel() or s[0] < 1e-10:
        raise ValueError('Text bank has no contrasts')
    return v[s > 1e-6 * s[0]].T.contiguous().to(text.device, torch.float32)


def components(x, y, bases):
    a, b = bases
    x, y = normalize(x.float(), dim=-1), normalize(y.float(), dim=-1)
    u, v = (x @ a) @ a.T, (y @ b) @ b.T
    return u, x - u, v, y - v


def scores(x, y, bases, mode):
    u, r, v, q = components(x, y, bases)
    if mode == 'mixed':
        return torch.stack((r @ v.T, u @ q.T))
    if mode == 'signed':
        return (r @ v.T - u @ q.T).unsqueeze(0)
    if mode == 'native':
        return (u @ v.T).unsqueeze(0)
    if mode == 'residual':
        return (r @ q.T).unsqueeze(0)
    if mode == 'raw':
        return ((u + r) @ (v + q).T).unsqueeze(0)
    raise ValueError(mode)


def centered(scores):
    # Uniform gallery measure. Row offsets cannot affect retrieval order.
    return scores - scores.mean(-1, keepdim=True)


def interaction_loss(features, bases, mode):
    photo, sketch, tp, ts = features[:4]
    a = centered(scores(sketch, photo, bases[0], mode))
    with torch.no_grad():
        b = centered(scores(ts, tp, bases[1], mode))
    # Measure the cosine over all query-gallery margins for each channel.
    # A small floor protects nearly empty channels. Identically zero
    # teacher channels carry no evidence and contribute no gradient.
    a, b = (z.flatten(1) for z in (a, b))
    denom = (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-6)
    return torch.where(b.norm(dim=-1)>1e-6, 1. - (a*b).sum(-1)/denom, 0.).mean()
