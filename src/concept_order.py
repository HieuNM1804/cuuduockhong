"""Rank disagreement under a shared edit in the vocabulary of seen classes."""
import torch
from torch.nn.functional import normalize


def normal(q, g, text, ids, mode, scale):
    """Lift each comparison to a homogeneous hyperplane in concept coordinates."""
    q, g, text = [normalize(x.float(), dim=-1) for x in (q,g,text)]
    text = text - text.mean(0, keepdim=True)
    def margin(x):
        return x[:, :1] - x[:, 1:]
    m = margin((q @ g.T).gather(1, ids)).unsqueeze(-1)
    slope = margin((g @ text.T)[ids])
    if mode != 'flat':
        slope = slope - m * (q @ text.T).unsqueeze(1)
    if mode == 'slope':
        m = torch.zeros_like(m)
    return torch.cat([m, slope * scale], dim=-1)


def disagreement(x, y):
    # For isotropic Gaussian homogeneous edits, disagreement probability
    # is angle/pi. The atan2 form avoids acos derivatives at coincident normals.
    valid = y.norm(dim=-1).gt(1e-6)
    a,b = normalize(x, dim=-1, eps=1e-6), normalize(y, dim=-1, eps=1e-6)
    angle = 2 * torch.atan2((a-b).norm(dim=-1), (a+b).norm(dim=-1).clamp_min(1e-8))
    return ((angle / torch.pi) * valid).sum() / valid.sum().clamp_min(1)


def concept_order(features, cfg):
    p,s,u,t,_,a,b,c,d = features
    mode = cfg['concept_order']
    scale = cfg.get('edit_scale', .5)
    if mode in ('rotation', 'centered_rotation'):
        centered = mode == 'centered_rotation'
        with torch.no_grad():
            ids = (normalize(t.float()) @ normalize(u.float()).T).topk(min(17,len(u)), dim=1).indices
            y = rotation_response(t,u,c,d,ids,centered)
        x = rotation_response(s,p,a.detach(),b.detach(),ids,centered)
        if cfg.get('permute_concepts'):
            x = x.roll(1,-1)
        return disagreement(x, y)
    if mode not in ('tangent', 'flat', 'slope', 'permute', 'reverse'):
        raise ValueError(mode)
    with torch.no_grad():
        u,t = normalize(u.float()), normalize(t.float())
        if mode == 'reverse':
            u,t = t,u
        ids = (t @ u.T).topk(min(17,len(u)), dim=1).indices
        y = normal(t,u,c+d,ids,mode,scale)
    if mode == 'reverse':
        s,p = p,s
    x = normal(s,p,a.detach()+b.detach(),ids,mode,scale)
    if mode == 'permute' or cfg.get('permute_concepts'):
        x = torch.cat([x[..., :1], x[..., 1:].roll(1,-1)],dim=-1)
    return disagreement(x, y)


def rotation_response(q, gallery, a, b, ids, centered=False):
    """Derivative of query-gallery margins under sketch-to-photo rotations."""
    q, g, a, b = [normalize(z.float(), dim=-1) for z in (q, gallery, a, b)]
    if centered:
        a, b = [normalize(z - z.mean(0, keepdim=True), dim=-1) for z in (a, b)]
    v = b - (a * b).sum(-1, keepdim=True) * a
    # Degenerate prompt planes have a zero generator.
    v = torch.where(v.norm(dim=-1, keepdim=True) > 1e-5, normalize(v, dim=-1), 0.)
    def contrast(matrix):
        values = (g @ matrix.T)[ids]
        return values[:, :1] - values[:, 1:]
    return (q @ a.T)[:, None] * contrast(v) - (q @ v.T)[:, None] * contrast(a)
