"""Seen-class residual distillation as an auxiliary to image/text KD."""
import math

import torch
from torch.nn import functional as F


def semantic_loss(features, labels, cfg):
    """Match relative evidence for alternative classes in the two CLIP spaces.

    Each candidate's background averages its scores over other categories,
    excluding both the query and candidate category. If none remain, use zero.
    Opposite-view teacher evidence weights errors but never changes their target.
    Add e.g. 0.25 * semantic_loss(...) to the unscaled modality loss.
    """
    ph, sk, tp, ts, active, ss, sp, tts, ttp = features
    if not active or any(x is None for x in (ss, sp, tts, ttp)):
        raise ValueError('Semantic KD requires an active teacher and both text banks.')
    size, classes = ph.size(0), ss.size(0)
    if not size or classes < 3 or any(x.size(0) != classes for x in (sp, tts, ttp)):
        raise ValueError('Expected a nonempty batch and at least three aligned seen classes.')
    if labels is None or labels.shape != (size,) or labels.dtype not in (torch.int32, torch.int64):
        raise ValueError('Expected one integer seen-class index per image pair.')
    temp = cfg.get('sem_temp', .04)
    cross = cfg.get('sem_cross', .5)
    bg = cfg.get('sem_bg', 1.)
    uniform = cfg.get('sem_uniform', .2)
    if not math.isfinite(temp) or temp <= 0 or not all(0 <= v <= 1 for v in (cross, bg, uniform)):
        raise ValueError('Use positive finite sem_temp and mixing fractions in [0, 1].')

    with torch.autocast(device_type=ph.device.type, enabled=False):
        y = labels.to(device=ph.device, dtype=torch.long)[:, None]
        valid = ph.new_ones((size, classes), dtype=torch.float32).scatter_(1, y, 0.)
        same = y.eq(y.T).float()
        count = same.sum(0, keepdim=True)
        pool = same / count
        other = (1. - same) / count
        support = other @ valid
        denom = torch.where(support > 0, support, 1.)

        def residual(image, text):
            score = F.normalize(image.float(), dim=-1) @ F.normalize(text.float(), dim=-1).T
            negatives = score * valid
            background = (other @ negatives) / denom
            return (negatives - bg * background) * valid / temp

        with torch.no_grad():
            tk, tf = residual(ts, tts), residual(tp, ttp)

        def match(student, target, opposite):
            emphasis = target.lerp(pool @ opposite, cross)
            w = emphasis.masked_fill(valid == 0, -torch.inf).softmax(-1)
            w = w.lerp(valid / (classes - 1), uniform)
            # Remove arbitrary per-image score offsets before robust regression.
            error = student - target
            offset = (w * error).sum(-1, keepdim=True)
            penalty = F.smooth_l1_loss(error, offset.expand_as(error), reduction='none')
            return (w * penalty).sum(-1).mean()

        return (match(residual(sk, ss.detach()), tk, tf)
                + match(residual(ph, sp.detach()), tf, tk))
