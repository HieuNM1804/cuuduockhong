"""Project a CLIP image onto shared, learned prompt directions at readout."""
import torch
from torch import nn
from torch.nn.functional import normalize


class OutputPrompts(nn.Module):
    def __init__(self, width, count, strength, temp=.07):
        super().__init__()
        if count < 2 or temp <= 0:
            raise ValueError('Use at least two prompts and positive temperature')
        generator = torch.Generator().manual_seed(427)
        self.keys = nn.Parameter(torch.randn(count, width, generator=generator) * .02)
        self.strength = strength
        self.temp = temp

    def forward(self, vector):
        q = normalize(vector.float(),dim=-1)
        k = normalize(self.keys.float(),dim=-1)
        att = (q @ k.T / self.temp).softmax(-1)
        delta = (att - 1./k.shape[0]) @ k
        # Keep only the update tangent to a unit vector. One dictionary for both domains.
        delta = delta - (q * delta).sum(-1,keepdim=True) * q
        return normalize(q + self.strength * delta,dim=-1)

    def hook(self, module, args, output):
        return self(output)


def configure(visual, config, state=None):
    readout = OutputPrompts(visual.proj.size(1), **config).to(visual.proj.device)
    if state is not None:
        readout.load_state_dict(state)
    return readout, visual.register_forward_hook(readout.hook)
