"""Use the frozen teacher's seen-photo retrieval depth to supervise sketch/text KD."""
from pathlib import Path
import torch
from torch.nn import functional as F


@torch.no_grad()
def photo_bank(dataset):
    keys = F.normalize(dataset.teacher_photo_features.cuda().float(), dim=-1)
    ids = [dataset.category_to_label[Path(f).parent.name] for f in dataset.all_photo_paths]
    if len(ids) != len(keys):
        raise ValueError('Mismatched training photo bank')
    return keys, torch.tensor(ids, device=keys.device)


@torch.no_grad()
def coverage(query, labels, bank, depth=200):
    keys, ids = bank
    if not 0 < depth <= len(keys):
        raise ValueError('Invalid retrieval depth')
    rank = (F.normalize(query.float(), dim=-1) @ keys.T).topk(depth).indices
    return (ids[rank] == labels[:, None]).float().mean(1)


@torch.no_grad()
def precision_weight(student, labels, fraction, mode):
    if mode == 'gap':
        confidence = student.float().softmax(-1).gather(1, labels[:,None]).squeeze(1)
        w = 1 + (fraction - confidence).clamp_min(0.)
    elif mode == 'trust':
        w = fraction
    else:
        raise ValueError('Expected gap or trust')
    return (w + 1.e-6) / (w.mean() + 1.e-6)


@torch.no_grad()
def depth_target(logits, labels, fraction, strength):
    """Keep the teacher's conditional odds between every pair of alternatives."""
    if not 0 <= strength <= 1:
        raise ValueError('Invalid mass interpolation')
    z = logits.float()
    y = labels[:, None]
    p = z.softmax(-1).gather(1, y)
    mass = p.lerp(fraction[:, None], strength).clamp(1.e-6, 1.-1.e-6)
    other = z.scatter(1, y, -torch.inf).logsumexp(-1, keepdim=True)
    return z.scatter(1, y, other + torch.logit(mass))
