"""Fixed transfer of visual evidence outside the span of seen text contrasts."""
import torch
from torch.nn.functional import normalize


@torch.no_grad()
def fit_transport(source, target, text):
    """Fit one shared partial isometry for both sketch and photo encoders."""
    if source.shape[0] != target.shape[0] or source.shape[1] < target.shape[1]:
        raise ValueError('Expected aligned observations and a wider teacher')
    source, target, text = (normalize(x.float()) for x in (source, target, text))
    origin = source.mean(0, keepdim=True)
    cross = (source - origin).T @ (target - target.mean(0, keepdim=True))
    left, _, right = torch.linalg.svd(cross, full_matrices=False)
    # Softmax is invariant to adding the same logit to every class. The
    # contrast span therefore needs only C-1 directions per template bank.
    contrasts = (text[1:] - text[:1]).T
    basis = torch.linalg.qr(contrasts, mode='reduced').Q
    return origin, left @ right, basis


@torch.no_grad()
def train_transport(model, pairs):
    """Only training images and frozen encoders are used in this fit."""
    xp, xs, tp, ts, _ = pairs
    y = torch.cat([model.clip_model.encode_image(b).float()
                   for x in (xp, xs) for b in x.flatten(0,1).split(512)])
    x = torch.cat([t.flatten(0,1) for t in (tp, ts)])
    text = torch.cat([model.get_student_text_features(k) for k in ('photo', 'sketch')])
    return fit_transport(x, y, text)


def transport_loss(features, fit, residual=True):
    """Match the two views separately, with one shared coordinate system."""
    origin, rotation, basis = fit
    student = normalize(torch.cat(features[:2]).float())
    teacher = (normalize(torch.cat(features[2:4]).detach().float()) - origin) @ rotation
    def directions(x):
        x = x - x.mean(0, keepdim=True)
        if residual:
            x = x - (x @ basis) @ basis.T
        return normalize(x)
    return 1 - (directions(student) * directions(teacher)).sum(-1).mean()
