"""Distill how each held-out text query orders the training examples."""
import torch
from src.modality import divergence


def text_retrieval(student, teacher, labels, cfg):
    """Reverse the retrieval direction for the seen text alternatives.

    A concept cannot point at an example of its own class. One distribution
    is formed per concept over the remaining batch slots. Teacher scores
    can be pooled by category-paired slot to expose shared confusions.
    """
    tau = cfg.get('column_temp', .035)
    if tau <= 0:
        raise ValueError('Expected positive text retrieval temperature')
    count = student[0].shape[1]
    mask = torch.arange(count, device=labels.device)[:, None] == labels[None, :]
    if cfg.get('include_match', False):
        mask = torch.zeros_like(mask)

    def columns(z):
        # Finite sentinel also makes a fully masked row uniform. Its
        # contribution is exactly zero and gradients are masked as well.
        return (z.T.float() / tau).masked_fill(mask, -1e4)

    q, p = [t.detach().float() for t in teacher]
    if cfg.get('paired_columns', True):
        q = p = (q + p) * .5
    return sum(divergence(columns(s), columns(t))
               for s, t in zip(student, (q, p)))
