"""Project semantic alternatives through relevant photos retrieved by a sketch."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def witness_target(query, text, bank, labels, tau, mode):
    # Only positives in the fixed teacher's seen gallery can contribute
    # text evidence. Retain the sketch's original label and AP separately.
    photos, ids = bank
    rank = (F.normalize(query.float(), dim=1) @ photos.T).topk(200).indices
    hit = ids[rank].eq(labels[:, None]).float()
    pos = torch.arange(1, 201, device=query.device)
    count = hit.sum(1, keepdim=True)
    confidence = hit.cumsum(1) / pos
    ap = (confidence * hit).sum(1, keepdim=True) / count.clamp_min(1)
    if mode == 'uniform':
        weights = hit
    elif mode == 'precision':
        weights = confidence * hit
    elif mode == 'boundary':
        weights = (1. - confidence) * hit
    else:
        raise ValueError(mode)
    mass = weights.sum(1, keepdim=True)
    weights = weights / mass.clamp_min(1.e-8)
    avg = torch.bmm(weights.unsqueeze(1), photos[rank]).squeeze(1)
    # Logarithmic pool across teacher photo-to-text distributions.
    # No unit normalization of the mean, so disagreement softens the target.
    return avg @ F.normalize(text.float(), dim=-1).T / tau, ap, mass.gt(0)
