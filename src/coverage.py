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
def ranked_classes(query, bank, depth):
    keys, ids = bank
    if not 0 < depth <= len(keys):
        raise ValueError('Invalid retrieval depth')
    rank = (F.normalize(query.float(), dim=-1) @ keys.T).topk(depth).indices
    return ids[rank]


@torch.no_grad()
def coverage(query, labels, bank, depth=200, statistic="precision"):
    hits = (ranked_classes(query, bank, depth) == labels[:, None]).float()
    if statistic == 'precision':
        return hits.mean(1)
    if statistic == 'ap':
        pos = torch.arange(1, depth + 1, device=hits.device)
        return (hits * hits.cumsum(1) / pos).sum(1) / hits.sum(1).clamp_min(1)
    raise ValueError('Unknown ranking statistic')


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
def depth_target(logits, labels, fraction, strength, direction='both'):
    """Keep the teacher's conditional odds between every pair of alternatives."""
    if not 0 <= strength <= 1:
        raise ValueError('Invalid mass interpolation')
    z = logits.float()
    y = labels[:, None]
    p = z.softmax(-1).gather(1, y)
    observed = fraction[:, None]
    if direction == 'raise':
        observed = torch.maximum(p, observed)
    elif direction == 'lower':
        observed = torch.minimum(p, observed)
    elif direction != 'both':
        raise ValueError('Unknown update direction')
    mass = p.lerp(observed, strength).clamp(1.e-6, 1.-1.e-6)
    other = z.scatter(1, y, -torch.inf).logsumexp(-1, keepdim=True)
    updated = z.scatter(1, y, other + torch.logit(mass))
    if direction == 'both':
        return updated
    # Preserve logits for inactive rows, even for nearly saturated probabilities.
    return torch.where(observed == p, z, updated)


@torch.no_grad()
def prefix_distribution(ranked, labels, classes, statistic='ap'):
    """Class distribution of a random retrieved item in a relevant prefix.

    Draw a positive rank uniformly, then a rank uniformly up to it. The
    probability of the true class is truncated AP, normalized by observed
    hits. With no hit use the full ranking, whose true-class mass is zero.
    Uniform sampling over the full list gives the precision control.
    """
    depth = ranked.shape[1]
    if depth < 1 or classes < 2:
        raise ValueError('Expected a nonempty ranking and at least two classes')
    weights = torch.full(ranked.shape, 1. / depth, device=ranked.device, dtype=torch.float32)
    if statistic == 'ap':
        hits = ranked.eq(labels[:, None]).float()
        counts = hits.sum(1, keepdim=True)
        ranks = torch.arange(1, depth+1, device=ranked.device)
        # Rank j belongs to every positive prefix ending at i >= j.
        reverse = (hits / ranks).flip(1).cumsum(1).flip(1)
        weights = torch.where(counts > 0, reverse / counts.clamp_min(1), weights)
    elif statistic != 'precision':
        raise ValueError('Expected ap or precision')
    distribution = weights.new_zeros(len(labels), classes)
    return distribution.scatter_add_(1, ranked, weights)


@torch.no_grad()
def prefix_target(logits, labels, ranked, strength=.25, statistic='ap'):
    """Mix the seen retrieval distribution with the sketch-text posterior."""
    if not 0 <= strength <= 1:
        raise ValueError('Invalid distribution interpolation')
    observed = prefix_distribution(ranked, labels, logits.size(1), statistic)
    prob = logits.float().softmax(-1).lerp(observed, strength)
    return prob.clamp_min(1e-12).log()
