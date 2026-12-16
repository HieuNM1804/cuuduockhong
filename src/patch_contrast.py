"""Condition two visual prompts on the patches they distinguish in each image."""
import torch
from torch.nn import functional as F


def contrast_prompts(x, strength, temperature=.1):
    """x is [CLS + patches + two prompts, batch, width]."""
    if x.ndim != 3 or len(x) < 4 or temperature <= 0:
        raise ValueError('Expected a positive temperature and two trailing prompts')
    p = x[-2:].float()
    patch = x[1:-2].float().transpose(0, 1)
    patch = F.layer_norm(patch, (x.shape[-1],))
    patch = patch - patch.mean(1, keepdim=True)
    axis = F.normalize(p[0] - p[1], dim=-1)
    score = (F.normalize(patch, dim=-1) * axis[:, None]).sum(-1) / temperature
    weight = score.softmax(1) - (-score).softmax(1)
    direction = (weight.unsqueeze(-1) * patch).sum(1)
    direction = F.layer_norm(direction, (x.shape[-1],))
    scale = p.std(dim=-1, keepdim=True, unbiased=False).detach()
    offset = strength * scale * torch.stack([direction, -direction])
    return torch.cat([x[:-2], (p + offset).to(x.dtype)])


class PatchContrast:
    def __init__(self, visual, tokens, settings):
        blocks = visual.transformer.resblocks
        depth = settings['depth']
        if tokens != 2 or not 1 <= depth <= len(blocks):
            raise ValueError('Use two tokens and a valid number of blocks')
        self.strength = settings['strength']
        self.temperature = settings.get('temperature', .1)
        self.handles = [b.register_forward_pre_hook(self.inject) for b in blocks[-depth:]]

    def inject(self, block, args):
        return (contrast_prompts(args[0], self.strength, self.temperature),)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
