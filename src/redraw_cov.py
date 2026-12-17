"""Predict covariance of other humans' retrieval scores from one sketch."""
import torch
from torch.nn.functional import normalize, cosine_similarity


def leave_one_out(group):
    """Rows padded with self indices. Only distinct group mates are active."""
    if group.ndim != 1 or not len(group) or group.min() < 0:
        raise ValueError('Expected a nonempty vector of nonnegative group ids')
    order = group.argsort(stable=True)
    sizes = group.bincount()
    start = (sizes.cumsum(0) - sizes)[group, None]
    n = sizes[group, None]
    offset = torch.arange(1, max(int(sizes.max()), 2), device=group.device)
    mate = order[start + (order.argsort()[:, None] - start + offset) % n]
    valid = offset < n
    rows = torch.arange(len(group), device=group.device)[:, None]
    return torch.where(valid, mate, rows), valid


@torch.no_grad()
def empirical(drawings, mask, photos):
    # Make changes of common score offsets unobservable in every drawing.
    z = normalize(drawings.float(), dim=-1) @ normalize(photos.float()).T
    z = z - z.mean(-1, keepdim=True)
    n = mask.sum(1)[:, None, None]
    valid = mask.unsqueeze(-1)
    mu = (z * valid).sum(1, keepdim=True) / n.clamp_min(1)
    residual = (z - mu) * valid
    return (residual.mT @ residual) / (n - 1).clamp_min(1)


def predicted(q, p, frame):
    # Independent unit-variance fluctuations of text coordinates.
    a = normalize(q.float()) @ frame.T
    b = normalize(p.float()) @ frame.T
    b = b - b.mean(0)
    return (b * a[:, None, :].square()) @ b.T


def centered(k, valid):
    flat = k.flatten(1)
    # Eliminate the component common to all queries in this gallery.
    flat = normalize(flat, eps=1e-8)
    m = valid[:, None].to(flat.dtype)
    return (flat - (flat*m).sum(0) / m.sum().clamp_min(1)) * m


class RedrawCovariance:
    def __init__(self, groups, features):
        index, valid = leave_one_out(groups)
        self.index = index.to(features.device)
        self.mask = valid.to(features.device)
        self.features = features
        self.stats = dict(eligible=int((valid.sum(1) >= 2).sum()), max_peers=index.size(1))

    def loss(self, rows, q, p, tp, frames, cfg):
        mode = cfg['covariance']
        if mode not in ('matched', 'permute', 'random', 'variance', 'rotate'):
            raise ValueError(mode)
        mask = self.mask[rows]
        teacher = empirical(self.features[self.index[rows]], mask, tp)
        if mode == 'permute':
            teacher = teacher.roll((1, 1), (1, 2))
        valid = (mask.sum(1) >= 2) & (teacher.flatten(1).norm(dim=1) > 1e-8)
        frame = frames['random' if mode == 'random' else 'text']
        if mode == 'rotate':
            if not hasattr(self, 'rotation'):
                rng = torch.Generator().manual_seed(85)
                rotation = torch.linalg.qr(torch.randn(len(frame),len(frame),generator=rng)).Q
                self.rotation = rotation.to(frame)
            frame = self.rotation @ frame
        def vector(x):
            if mode == 'variance':
                x = x.diagonal(dim1=1, dim2=2)
            return centered(x, valid)
        target = vector(teacher)
        active = valid & (target.norm(dim=1) > 1e-6)
        def dist(a, b):
            y = vector(predicted(a, b, frame))
            cost = 1 - cosine_similarity(y, target, dim=1, eps=1e-6)
            return (cost * active).sum() / active.sum().clamp_min(1)
        return dist(q, p.detach()) + cfg['photo_ratio'] * dist(q.detach(), p)
